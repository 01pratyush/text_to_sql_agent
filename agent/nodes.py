"""The nodes: the steps of the graph.

An LLM node is built by a make_* function that takes its model, so tests can
pass a fake. The models come from llm_config.build_llm: structured-output
models return {"raw", "parsed", "parsing_error"}; respond's is a plain chat model.
"""

import json
import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.prompts import RESPOND_PROMPT, SQL_PROMPT, UNDERSTAND_PROMPT
from agent.state import FailedAttempt, State, Understanding
from database import QueryResult, execute_select, format_rows

log = logging.getLogger("agent")


def make_understand(llm):
    def understand(state: State) -> dict:
        # The system prompt is added on every call instead of being stored in state,
        # so changing it takes effect without touching saved conversations
        out = llm.invoke([SystemMessage(content=UNDERSTAND_PROMPT)] + state["messages"])
        result = out["parsed"]
        fallback = result is None
        # Both guards lean towards data: not answering a real question is the worse mistake
        if fallback:
            # Output that doesn't fit the schema: go on with the message as the user wrote it
            result = Understanding(needs_data=True, question=state["messages"][-1].content,
                                   assumptions=[], reply="")
        elif not result.needs_data and not result.reply.strip():
            # A chat turn with nothing to say: treat it as a data question instead
            result = result.model_copy(update={"needs_data": True, "reply": ""})
        log.info("understand_result", extra={
            "needs_data": result.needs_data,
            "question": result.question,
            "assumptions": result.assumptions,
            "reply": result.reply or None,
            "fallback": fallback,
            "parsing_error": str(out["parsing_error"]) if fallback else None,
        })
        return {
            "understanding": result,
            # The first node of every turn, so it clears the last turn's attempts
            "failed_attempts": [],
        }

    return understand


def format_sql_request(u: Understanding, failed: list[FailedAttempt]) -> str:
    """The question, its assumptions and any failed attempts, as the SQL writer's message."""
    text = f"Question: {u.question}"
    if u.assumptions:
        text += "\nAssumptions:\n" + "\n".join(f"- {a}" for a in u.assumptions)
    if failed:
        # All of them, oldest first, so it doesn't go back to a query that already failed
        text += "\nPrevious attempts, which failed:"
        for i, f in enumerate(failed, 1):
            text += f"\n{i}. SQL: {f.sql or 'none'}\n   Problem: {f.problem}"
    return text


def make_generate_sql(llm):
    """It sees only the understood question (and this turn's failed attempts), never the conversation."""

    def generate_sql(state: State) -> dict:
        failed = state["failed_attempts"]
        out = llm.invoke([SystemMessage(content=SQL_PROMPT),
                          HumanMessage(content=format_sql_request(state["understanding"], failed))])
        sql = out["parsed"].sql.strip() if out["parsed"] else None
        log.info("sql_generated", extra={
            "attempt": len(failed) + 1,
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


# At most this many retries per turn, so at most MAX_RETRIES + 1 attempts
MAX_RETRIES = 2


def check(sql: str | None, result: QueryResult) -> tuple[str | None, str | None]:
    """(kind, problem) for an attempt that went wrong, or (None, None) if it's fine.
    problem is written for generate_sql, which reads it on its next try."""
    if sql is None:
        return "no_sql", "Your reply contained no valid SQL."
    if result.error:
        return "error", f"The query failed: {result.error}"
    # True for no rows, and for rows of only NULLs: a SUM or AVG over no rows still returns one row
    if all(v is None for row in result.rows for v in row):
        return "empty", "The query returned no data. Check filter values and conditions against the data notes."
    return None, None


def validate(state: State) -> dict:
    """Decide what happens after execute: done ("ok"), try again ("retry"), or give up ("failed")."""
    failed = state["failed_attempts"]
    kind, problem = check(state["sql"], state["result"])
    retries_left = len(failed) < MAX_RETRIES

    if kind is None:
        status = "ok"
    elif kind == "empty" and (not retries_left or any(f.kind == "empty" for f in failed)):
        # No data can be the right answer: accept it once it was retried, or when out of retries
        status = "ok"
    elif retries_left:
        status = "retry"
    else:
        status = "failed"

    if status != "ok":
        failed = failed + [FailedAttempt(sql=state["sql"], kind=kind, problem=problem)]
    log.info("validation", extra={
        "attempt": len(state["failed_attempts"]) + 1,
        "status": status,
        "kind": kind,
        "problem": problem,
    })
    return {"status": status, "failed_attempts": failed}


def format_respond_request(state: State) -> str:
    """The question, its assumptions, the SQL and its result, as the answer writer's message."""
    u, result = state["understanding"], state["result"]
    text = f"Question: {u.question}"
    if u.assumptions:
        text += "\nAssumptions:\n" + "\n".join(f"- {a}" for a in u.assumptions)
    shown = f"first {len(result.rows)} rows, more exist" if result.truncated else f"{len(result.rows)} rows"
    text += f"\nSQL: {state['sql']}\nResult ({shown}):\n{format_rows(result.columns, result.rows)}"
    return text


def make_respond(llm):
    """The answer the user reads, and the turn's one reply in the conversation.
    llm is a plain chat model (text replies, no schema)."""

    def respond(state: State) -> dict:
        u = state["understanding"]
        # Chat turns are checked first: on them status, sql and result still hold
        # the previous turn's values, which must not be answered from
        if not u.needs_data:
            path, answer = "chat", u.reply
        elif state["status"] == "ok":
            reply = llm.invoke([SystemMessage(content=RESPOND_PROMPT),
                                HumanMessage(content=format_respond_request(state))])
            path, answer = "answer", reply.content
        else:
            # Out of retries: nothing to answer from, so no LLM call
            failed = state["failed_attempts"]
            path = "failed"
            answer = f"I couldn't get a working query after {len(failed)} attempts. Last problem: {failed[-1].problem}"
        log.info("respond", extra={"path": path, "answer": answer})

        # The next turn's understand reads this, so it holds how the question was
        # understood and the answer, but not the SQL or the rows
        content = json.dumps({"question": u.question, "assumptions": u.assumptions, "answer": answer},
                             ensure_ascii=False)
        return {"messages": [AIMessage(content=content)]}

    return respond
