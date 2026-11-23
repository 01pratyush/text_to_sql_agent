import logging
import sys

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from agent_callbacks import LoggingCallbackHandler
from llm_config import build_llm, get_provider_config
from log_config import run_context, setup_logging
from sql_tools import SQL_TOOLS, schema_summary
from submission import NUDGE_TEXT, find_submission, submit_answer, submitted_in_last_step, was_nudged
from tracing import setup_tracing

log = logging.getLogger("cli")

load_dotenv()

# Windows consoles default to cp1252, which can't print some characters LLMs emit
sys.stdout.reconfigure(encoding="utf-8")

# Which provider and models to use: see llm_config.py
LLM_CONFIG = get_provider_config()
# Safety limit on the agent <-> tools cycle within one user turn. Counts graph
# steps (node runs), not rounds: agent + tools = 2 steps per round, so 25 allows
# ~12 rounds (exploring the schema and fixing failed queries takes several)
RECURSION_LIMIT = 25

SYSTEM_PROMPT = f"""You are a data analyst answering questions about a DuckDB database \
(the TPC-H benchmark: customers, orders, line items, parts, suppliers, nations, regions).

How to work:
1. The database schema is below, so don't call list_tables or describe_table just to
   learn it. Use the exact column names shown. Call describe_table only when you need
   example values from a table.
2. Write one DuckDB SELECT query and run it with run_sql. You must do this before
   answering: SQL written in your reply is not executed and gives the user no answer.
3. If the query fails or the result looks wrong, read the error, fix the query, and retry.
4. Results are capped at 50 rows, so aggregate in SQL or use ORDER BY ... LIMIT.
5. Finish every reply by calling submit_answer. Don't reply in plain text.

How to answer (with submit_answer):
- status "answered": write the answer in plain language, stating the actual values from
  the run_sql result, and pass the query it is based on as sql, exactly as you ran it.
  The user doesn't read SQL, so don't put SQL in the answer text.
- status "clarify": the question is ambiguous; ask the user what they meant.
- status "decline": the data can't answer the question; say why instead of guessing.
- Never state a number or fact that didn't come from a tool result.

Database schema:
{schema_summary()}"""

# list_tables, describe_table and run_sql live in sql_tools.py; submit_answer,
# which ends the turn, lives in submission.py
TOOLS = SQL_TOOLS + [submit_answer]


llm_with_tools = build_llm(LLM_CONFIG, TOOLS)


# ---------------------------------------------------------------------------
# Nodes: the steps of the graph
# ---------------------------------------------------------------------------

def agent(state: MessagesState):
    """Call the LLM with the conversation so far."""
    # The system prompt is added on every call instead of being stored in state,
    # so changing it takes effect without touching saved conversations
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    # Returning a list *appends* to state["messages"] (the add_messages reducer)
    return {"messages": [response]}


# ToolNode runs every tool call in the last AIMessage and returns ToolMessages
# with matching tool_call_ids. By default it only catches invalid arguments
# (sent back to the model as text); any other exception a tool raises stops
# the graph, so the tools return expected errors (bad SQL, unknown table,
# rejected submission) as strings instead of raising. It also fills in
# submit_answer's InjectedState argument with the current graph state
tool_node = ToolNode(TOOLS)


def nudge(state: MessagesState):
    """Remind the agent to call submit_answer after it replied in plain text."""
    return {"messages": [HumanMessage(content=NUDGE_TEXT)]}


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def after_agent(state: MessagesState) -> str:
    if state["messages"][-1].tool_calls:
        return "tools"
    # A plain-text reply instead of submit_answer: remind it once per turn,
    # then give up (the CLI shows the text; the eval scores it no_submission)
    return END if was_nudged(state["messages"]) else "nudge"


def after_tools(state: MessagesState) -> str:
    # An accepted submit_answer ends the turn; anything else goes back to the model
    return END if submitted_in_last_step(state["messages"]) else "agent"


# ---------------------------------------------------------------------------
# Graph: nodes + edges form the inner loop
#
#   START -> agent --(tool calls)--> tools --(answer submitted)--> END
#              ^  \                    |
#              |   \                   \--(otherwise)--> agent
#              |    \--(plain text, first time)--> nudge -> agent
#              |     \--(plain text again)--> END
# ---------------------------------------------------------------------------

builder = StateGraph(MessagesState)
builder.add_node("agent", agent)
builder.add_node("tools", tool_node)
builder.add_node("nudge", nudge)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", after_agent, ["tools", "nudge", END])
builder.add_conditional_edges("tools", after_tools, ["agent", END])
builder.add_edge("nudge", "agent")

# The checkpointer saves state after every step, keyed by thread_id.
# InMemorySaver keeps it in RAM, so history is lost when the program exits
graph = builder.compile(checkpointer=InMemorySaver())


def make_config(thread_id: str) -> dict:
    """Run config for one conversation: its thread, the step limit, and the
    logging callbacks (passed down to every LLM and tool call in the run)."""
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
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
    print("Chat started. Type 'exit' to quit, 'history' to see the messages list, "
          "'sql' to see the query behind the last answer.")
    print("Tool calls are logged below each question (set LOG_LEVEL=WARNING to hide them).\n")

    last_sql = None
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
        if user_input.lower() == "sql":
            print(f"SQL: {last_sql}\n" if last_sql else "No query behind the last answer.\n")
            continue

        # Only the NEW message is sent; earlier ones are loaded from the checkpointer
        inputs = {"messages": [HumanMessage(content=user_input)]}
        # One run_id per turn: every LLM and tool event in this turn is tagged with it
        last_sql = None
        with run_context() as run_id:
            log.info("turn_start", extra={"question": user_input})
            try:
                # run_id in the metadata tags this turn's Phoenix trace, matching the logs
                result = graph.invoke(inputs, {**config, "metadata": {"run_id": run_id}})
                submission = find_submission(result["messages"])
                if submission:
                    reply, last_sql = submission["answer"], submission["sql"]
                    log.info("turn_end", extra={"status": "ok", "answer_status": submission["status"]})
                else:
                    # Still replied in plain text after the reminder: show that text
                    reply = result["messages"][-1].content
                    log.warning("turn_end", extra={"status": "no_submission"})
            except GraphRecursionError:
                reply = "Stopped: too many tool calls in one turn."
                log.warning("turn_end", extra={"status": "recursion_limit"})
            except Exception:
                log.exception("turn_end", extra={"status": "error"})
                reply = "Sorry, something went wrong (details are in logs/agent.jsonl)."
        print(f"Bot: {reply}\n")


if __name__ == "__main__":
    main()
