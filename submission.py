"""The submit_answer tool: how the agent hands in its final answer.

The agent ends a turn by calling submit_answer instead of replying in plain
text. That gives the CLI and the eval a structured result: the answer text,
the SQL it is based on, and whether the agent answered, asked for
clarification or declined.

The SQL must be a query that already ran successfully in this turn, so the
agent has seen the result it is reporting.

Kept apart from sql_tools.py: this tool never touches the database. It reads
the conversation (LangGraph state) to decide whether the turn can end.
"""

import logging
from typing import Annotated, Literal

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from sql_tools import is_error_result

log = logging.getLogger("submission")

# What submit_answer returns when it accepts an answer; the graph ends on it
ACCEPTED = "Answer submitted."

# Sent once in a turn if the agent replies in plain text instead of submitting.
# It's a HumanMessage (the most widely supported mid-conversation message), so
# the text says it comes from the system, not the user
NUDGE_TEXT = ("[Automatic reminder, not from the user] You replied without calling "
              "submit_answer. Call submit_answer now to give your final answer.")


def _is_nudge(m) -> bool:
    return isinstance(m, HumanMessage) and m.content == NUDGE_TEXT


def current_turn(messages: list) -> list:
    """The messages since the user's latest question (reminders don't start a new turn)."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage) and not _is_nudge(messages[i]):
            return messages[i:]
    return messages


def was_nudged(messages: list) -> bool:
    """Whether the reminder was already sent in the current turn."""
    return any(_is_nudge(m) for m in current_turn(messages))


def _normalize_sql(sql: str) -> str:
    # Whitespace and a trailing semicolon don't change a query. Case is kept,
    # since it matters inside string literals ('GERMANY' vs 'germany')
    return " ".join(sql.split()).rstrip(";").strip()


def _sql_runs(messages: list) -> list[tuple[str, bool]]:
    """(normalized sql, succeeded) for each run_sql call in the current turn."""
    turn = current_turn(messages)
    results = {m.tool_call_id: m for m in turn if isinstance(m, ToolMessage)}
    runs = []
    for m in turn:
        if not isinstance(m, AIMessage):
            continue
        for tc in m.tool_calls:
            result = results.get(tc["id"])
            if tc["name"] == "run_sql" and result is not None:
                ok = result.status != "error" and not is_error_result(result.content)
                runs.append((_normalize_sql(tc["args"].get("query", "")), ok))
    return runs


@tool(parse_docstring=True)
def submit_answer(
    answer: str,
    status: Literal["answered", "clarify", "decline"],
    state: Annotated[dict, InjectedState],
    sql: str | None = None,
) -> str:
    """Give your final answer to the user. Call this once, as the last step of every reply.

    Args:
        answer: The reply shown to the user, in plain language. State the actual values
            from the run_sql result. Don't include SQL; the user doesn't read it.
        status: "answered" if the answer comes from a query result; "clarify" if the
            question is ambiguous and the answer asks the user what they meant;
            "decline" if the data can't answer the question and the answer says why.
        sql: The query your answer is based on, exactly as you ran it with run_sql.
            Required when status is "answered".
    """
    # state is filled in by ToolNode with the graph state; the model never sees it
    if not answer.strip():
        return "Error: answer is empty. Write the reply for the user."
    if status == "answered" and not sql:
        return "Error: sql is required when status is 'answered'. Pass the query your answer is based on."
    if sql:
        target = _normalize_sql(sql)
        matches = [ok for query, ok in _sql_runs(state["messages"]) if query == target]
        if not matches:
            log.warning("submission_rejected", extra={"reason": "sql_not_run"})
            return ("Error: this sql was not run with run_sql in this turn. Run it first and "
                    "check the result, or pass the query you already ran exactly as you ran it.")
        if not any(matches):
            log.warning("submission_rejected", extra={"reason": "sql_failed"})
            return "Error: this sql failed when you ran it. Fix it and run it again before submitting."
    log.info("submission_accepted", extra={"status": status, "has_sql": bool(sql)})
    return ACCEPTED


def find_submission(messages: list) -> dict | None:
    """The accepted submit_answer arguments in the current turn ({answer, status, sql}),
    or None if the agent didn't submit one."""
    turn = current_turn(messages)
    accepted_ids = {m.tool_call_id for m in turn
                    if isinstance(m, ToolMessage) and m.content == ACCEPTED}
    submission = None
    for m in turn:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                if tc["name"] == "submit_answer" and tc["id"] in accepted_ids:
                    submission = {"answer": tc["args"].get("answer"),
                                  "status": tc["args"].get("status"),
                                  "sql": tc["args"].get("sql")}
    return submission


def submitted_in_last_step(messages: list) -> bool:
    """Whether the tool results just added include an accepted submission."""
    for m in reversed(messages):
        if not isinstance(m, ToolMessage):
            return False
        if m.content == ACCEPTED:
            return True
    return False
