"""The nodes' output schemas, and the graph state they are stored in.

An output schema is what one LLM node must return (sent to the provider as a
JSON schema). State is what the graph keeps: the conversation, plus one field
per node output, which the next nodes read.
"""

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

from database import QueryResult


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


# Our own classes stored in State; the checkpointer only loads back types it was told about
STATE_TYPES = [Understanding, QueryResult]
