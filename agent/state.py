"""The nodes' output schemas, and the graph state they are stored in.

An output schema is what one LLM node must return (sent to the provider as a
JSON schema). State is what the graph keeps: the conversation, plus one field
per node output, which the next nodes read.
"""

from typing import Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

from database import QueryResult


class Understanding(BaseModel):
    """The user's latest message: either a data question, made standalone, or a message
    understand replies to itself (small talk, questions about the agent, off-topic requests).
    No defaults: strict JSON-schema output needs every field to be required."""
    # First, so the model decides what kind of message it is before writing the rest
    needs_data: bool = Field(description="True if answering needs any number or fact from the data")
    question: str = Field(description="The latest message as a question answerable without the conversation")
    assumptions: list[str] = Field(description="Interpretation choices the user didn't state; empty if none")
    reply: str = Field(description="When needs_data is false, the reply to the user; otherwise empty")


class SqlQuery(BaseModel):
    """One DuckDB query that answers the question."""
    sql: str = Field(description="A single DuckDB SELECT statement")


class FailedAttempt(BaseModel):
    """An attempt validate found a problem with, kept for generate_sql's next try."""
    sql: str | None                             # None if no SQL was generated
    kind: Literal["no_sql", "error", "empty"]
    problem: str                                # the feedback generate_sql reads


class State(MessagesState):
    # messages (from MessagesState): the conversation, appended to each turn.
    # The other fields are overwritten every turn
    understanding: Understanding          # from understand
    sql: str | None                       # from generate_sql; None if none could be generated
    result: QueryResult                   # from execute
    failed_attempts: list[FailedAttempt]  # from validate; reset to [] by understand each turn
    status: Literal["ok", "retry", "failed"]  # from validate: what happens next


# Our own classes stored in State; the checkpointer only loads back types it was told about
STATE_TYPES = [Understanding, QueryResult, FailedAttempt]
