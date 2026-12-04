"""The nodes: the steps of the graph.

An LLM node is built by a make_* function that takes its model, so tests can
pass a fake. The model is a structured-output model from llm_config.build_llm,
which returns {"raw", "parsed", "parsing_error"}.
"""

import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.prompts import SQL_PROMPT, UNDERSTAND_PROMPT
from agent.state import State, Understanding
from database import QueryResult, execute_select

log = logging.getLogger("agent")


def make_understand(llm):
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
    """It sees only the understood question, never the conversation."""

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
