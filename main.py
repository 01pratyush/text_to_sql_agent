"""The text-to-SQL agent: a fixed LangGraph pipeline, built one node at a time.

So far:
  understand    turns the user's latest message (a new question or a follow-up)
                into a standalone question plus the assumptions made to interpret
                it. The only node that reads the conversation history.
  generate_sql  writes one DuckDB query for that question, knowing the schema.
  execute       runs it safely (database.execute_select); code, no LLM.

    python main.py
"""

import logging
import sys
import warnings

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import BaseModel, Field

from agent_callbacks import LoggingCallbackHandler
from database import MAX_ROWS, QueryResult, data_notes, execute_select, format_rows, schema_summary
from llm_config import build_llm, get_provider_config
from log_config import run_context, setup_logging
from tracing import setup_tracing

log = logging.getLogger("agent")

load_dotenv()

# Windows consoles default to cp1252, which can't print some characters LLMs emit
sys.stdout.reconfigure(encoding="utf-8")

# langchain_openai (under ChatCerebras) dumps the SDK's structured-output response,
# whose "parsed" field is typed None, so Pydantic warns on every call. The parsed
# output is unaffected
warnings.filterwarnings("ignore", message="Pydantic serializer warnings", category=UserWarning)

# Which provider and models to use: see llm_config.py
LLM_CONFIG = get_provider_config()

# No database schema here: this node works on language only. Tables, columns and
# formulas are decided later, by the node that writes the SQL
UNDERSTAND_PROMPT = """You read a conversation with a user who asks questions about \
business data: customers, orders, products, suppliers and the countries and regions they are in.

Rewrite the user's latest message as a standalone question: one that can be answered
correctly by someone who sees only that question, not the conversation.

Rules:
1. Resolve references to earlier turns ("that", "those customers", "and for 1996?",
   "break it down by month") using the conversation.
2. If the latest message is a new question unrelated to earlier turns, don't carry
   anything over from them.
3. Keep everything the user stated: numbers, names, filters, time ranges, limits, sort
   order. Don't add requirements the user didn't ask for.
4. List as assumptions only how you read vague wording the user didn't spell out, where
   another reading would change the answer: what "top" is ranked by, what "recent" or
   "big" means. Don't mention tables, columns or formulas.
   If the question is already precise, return it unchanged with no assumptions.
5. Don't write SQL."""

# Everything the model needs to know about the database goes here, read from
# the database once at startup
SQL_PROMPT = f"""You write one DuckDB SELECT query that answers a question about the \
TPC-H database (customers, orders, line items, parts, suppliers, nations, regions).

Rules:
1. Write exactly one SELECT statement. Use the exact table and column names below.
2. Follow the given assumptions.
3. Aggregate in SQL. When listing rows, use ORDER BY ... LIMIT unless the question asks
   for every row; at most {MAX_ROWS} rows of a result are kept.

Database schema:
{schema_summary()}

Data notes (every value of the categorical columns, and the range of each date column):
{data_notes()}"""


class Understanding(BaseModel):
    """The user's latest message, as a standalone question."""
    question: str = Field(description="The latest message as a question answerable without the conversation")
    assumptions: list[str] = Field(description="Interpretation choices the user didn't state; empty if none")


class SqlQuery(BaseModel):
    """One DuckDB query that answers the question."""
    sql: str = Field(description="A single DuckDB SELECT statement")


class State(MessagesState):
    # messages (from MessagesState): the conversation, appended to each turn.
    # The other fields are overwritten every turn
    understanding: Understanding   # from understand
    sql: str | None                # from generate_sql; None if none could be generated
    result: QueryResult            # from execute


# ---------------------------------------------------------------------------
# Nodes: the steps of the graph
# ---------------------------------------------------------------------------

def make_understand(llm):
    """The understand node, calling llm: a structured-output model built by llm_config.build_llm,
    which returns {"raw", "parsed", "parsing_error"} (tests pass a fake)."""

    def understand(state: State) -> dict:
        # The system prompt is added on every call instead of being stored in state,
        # so changing it takes effect without touching saved conversations
        out = llm.invoke([SystemMessage(content=UNDERSTAND_PROMPT)] + state["messages"])
        result = out["parsed"]
        fallback = result is None
        if fallback:
            # Output that doesn't fit the schema: go on with the message as the user wrote it
            result = Understanding(question=state["messages"][-1].content, assumptions=[])
        log.info("understand_result", extra={
            "question": result.question,
            "assumptions": result.assumptions,
            "fallback": fallback,
            "parsing_error": str(out["parsing_error"]) if fallback else None,
        })
        return {
            "understanding": result,
            # The reply joins the conversation, so the next turn sees how this one was understood
            # (temporary: the respond node will write the turn's reply once it exists)
            "messages": [AIMessage(content=result.model_dump_json())],
        }

    return understand


def format_sql_request(u: Understanding) -> str:
    """The question and its assumptions, as the SQL writer's message."""
    text = f"Question: {u.question}"
    if u.assumptions:
        text += "\nAssumptions:\n" + "\n".join(f"- {a}" for a in u.assumptions)
    return text


def make_generate_sql(llm):
    """The generate_sql node, calling llm (structured output, as for understand).
    It sees only the understood question, never the conversation."""

    def generate_sql(state: State) -> dict:
        out = llm.invoke([SystemMessage(content=SQL_PROMPT),
                          HumanMessage(content=format_sql_request(state["understanding"]))])
        sql = out["parsed"].sql.strip() if out["parsed"] else None
        log.info("sql_generated", extra={
            "sql": sql,
            "parsing_error": str(out["parsing_error"]) if sql is None else None,
        })
        return {"sql": sql}

    return generate_sql


def execute(state: State) -> dict:
    """Run the generated SQL. database.execute_select logs the outcome."""
    if state["sql"] is None:
        return {"result": QueryResult(error="no SQL was generated")}
    return {"result": execute_select(state["sql"])}


# ---------------------------------------------------------------------------
# Graph
#
#   START -> understand -> generate_sql -> execute -> END
# ---------------------------------------------------------------------------

def build_graph(understand_llm, sql_llm):
    builder = StateGraph(State)
    builder.add_node("understand", make_understand(understand_llm))
    builder.add_node("generate_sql", make_generate_sql(sql_llm))
    builder.add_node("execute", execute)
    builder.add_edge(START, "understand")
    builder.add_edge("understand", "generate_sql")
    builder.add_edge("generate_sql", "execute")
    builder.add_edge("execute", END)
    # The checkpointer saves state after every step, keyed by thread_id.
    # InMemorySaver keeps it in RAM, so history is lost when the program exits.
    # It only loads back types it knows (messages, dates, Decimals...), so our
    # own classes stored in State are registered here
    serde = JsonPlusSerializer(allowed_msgpack_modules=[Understanding, QueryResult])
    return builder.compile(checkpointer=InMemorySaver(serde=serde))


graph = build_graph(build_llm(LLM_CONFIG, Understanding), build_llm(LLM_CONFIG, SqlQuery))


def make_config(thread_id: str) -> dict:
    """Run config for one conversation: its thread and the logging callbacks
    (passed down to every LLM call in the run)."""
    return {
        "configurable": {"thread_id": thread_id},
        "callbacks": [LoggingCallbackHandler()],
    }


# ---------------------------------------------------------------------------
# Outer loop: the multi-turn chat. History lives in the checkpointer.
# ---------------------------------------------------------------------------

def main():
    setup_logging()
    setup_tracing("text-to-sql-chat")
    config = make_config("chat-1")
    log.info("session_start", extra={"provider": LLM_CONFIG.name, "model": LLM_CONFIG.model, "thread_id": "chat-1"})
    print("Chat started. Type 'exit' to quit, 'history' to see the messages list.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break
        if user_input.lower() == "history":
            # Read the saved state for this thread from the checkpointer
            for m in graph.get_state(config).values.get("messages", []):
                m.pretty_print()
            continue

        # Only the NEW message is sent; earlier ones are loaded from the checkpointer
        inputs = {"messages": [HumanMessage(content=user_input)]}
        # One run_id per turn: every event in this turn is tagged with it
        with run_context() as run_id:
            log.info("turn_start", extra={"question": user_input})
            try:
                # run_id in the metadata tags this turn's Phoenix trace, matching the logs
                result = graph.invoke(inputs, {**config, "metadata": {"run_id": run_id}})
                # Temporary, until the respond node writes a reply: show the SQL and its result too
                query = result["result"]
                reply = "\n".join([
                    result["messages"][-1].content,
                    f"SQL: {result['sql']}",
                    f"Error: {query.error}" if query.error else format_rows(query.columns, query.rows)
                    + ("\n(more rows exist)" if query.truncated else ""),
                ])
                log.info("turn_end", extra={"status": "ok"})
            except Exception:
                log.exception("turn_end", extra={"status": "error"})
                reply = "Sorry, something went wrong (details are in logs/agent.jsonl)."
        print(f"Bot: {reply}\n")


if __name__ == "__main__":
    main()
