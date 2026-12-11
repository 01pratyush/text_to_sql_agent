"""Wiring the nodes into a graph:

    START -> understand --needs data--> generate_sql -> execute -> validate --"ok"/"failed"--> respond -> END
                 |                           ^                       |                          ^
                 |                           +--------"retry"--------+                          |
                 +--------------------------- no data needed (chat) ----------------------------+
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from agent.nodes import execute, make_generate_sql, make_respond, make_understand, validate
from agent.state import STATE_TYPES, SqlQuery, State, Understanding
from agent_callbacks import LoggingCallbackHandler
from llm_config import ProviderConfig, build_llm


def build_graph(understand_llm, sql_llm, respond_llm):
    """The graph, with the given models (tests pass fakes)."""
    builder = StateGraph(State)
    builder.add_node("understand", make_understand(understand_llm))
    builder.add_node("generate_sql", make_generate_sql(sql_llm))
    builder.add_node("execute", execute)
    builder.add_node("validate", validate)
    builder.add_node("respond", make_respond(respond_llm))
    builder.add_edge(START, "understand")
    # Messages that need no data (small talk, questions about the agent) skip the SQL steps
    builder.add_conditional_edges("understand",
                                  lambda s: "generate_sql" if s["understanding"].needs_data else "respond")
    builder.add_edge("generate_sql", "execute")
    builder.add_edge("execute", "validate")
    # validate decides; the retry limit is enforced there, so this loop always ends
    builder.add_conditional_edges("validate", lambda s: "generate_sql" if s["status"] == "retry" else "respond")
    builder.add_edge("respond", END)
    # The checkpointer saves state after every step, keyed by thread_id.
    # InMemorySaver keeps it in RAM, so history is lost when the program exits.
    # It only loads back types it knows (messages, dates, Decimals...), so our
    # own classes stored in State are registered here
    serde = JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)
    return builder.compile(checkpointer=InMemorySaver(serde=serde))


def create_graph(provider: ProviderConfig):
    """The graph, with real models from the given provider."""
    return build_graph(build_llm(provider, Understanding), build_llm(provider, SqlQuery), build_llm(provider))


def make_config(thread_id: str) -> dict:
    """Run config for one conversation: its thread and the logging callbacks
    (passed down to every LLM call in the run)."""
    return {
        "configurable": {"thread_id": thread_id},
        "callbacks": [LoggingCallbackHandler()],
    }
