"""The text-to-SQL agent: a fixed LangGraph pipeline, built one node at a time.

So far it has one node, understand: it turns the user's latest message (a new
question or a follow-up) into a standalone question plus the assumptions made
to interpret it. The later nodes will read only that question, never the history.

    python main.py
"""

import logging
import sys
import warnings

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import BaseModel, Field

from agent_callbacks import LoggingCallbackHandler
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


class Understanding(BaseModel):
    """The user's latest message, as a standalone question."""
    question: str = Field(description="The latest message as a question answerable without the conversation")
    assumptions: list[str] = Field(description="Interpretation choices the user didn't state; empty if none")


class State(MessagesState):
    # messages (from MessagesState): the conversation, appended to each turn
    question: str
    assumptions: list[str]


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
            "question": result.question,
            "assumptions": result.assumptions,
            # The reply joins the conversation, so the next turn sees how this one was understood
            "messages": [AIMessage(content=result.model_dump_json())],
        }

    return understand


# ---------------------------------------------------------------------------
# Graph
#
#   START -> understand -> END
# ---------------------------------------------------------------------------

def build_graph(llm):
    builder = StateGraph(State)
    builder.add_node("understand", make_understand(llm))
    builder.add_edge(START, "understand")
    builder.add_edge("understand", END)
    # The checkpointer saves state after every step, keyed by thread_id.
    # InMemorySaver keeps it in RAM, so history is lost when the program exits
    return builder.compile(checkpointer=InMemorySaver())


graph = build_graph(build_llm(LLM_CONFIG, Understanding))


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
                reply = result["messages"][-1].content
                log.info("turn_end", extra={"status": "ok"})
            except Exception:
                log.exception("turn_end", extra={"status": "error"})
                reply = "Sorry, something went wrong (details are in logs/agent.jsonl)."
        print(f"Bot: {reply}\n")


if __name__ == "__main__":
    main()
