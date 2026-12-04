"""The TPC-H DuckDB database, as the agent sees it.

  schema_summary()     tables and columns, for the SQL prompt
  data_notes()         the values of categorical columns and the date ranges, for the SQL prompt
  execute_select(sql)  run one query safely and return a QueryResult
  format_rows()        render rows as a compact table an LLM can read

Safety is enforced in code, not just in the prompt:
  1. The connection is opened read_only, so DuckDB itself rejects writes.
  2. execute_select parses the query and only allows a single SELECT statement.
  3. Results are capped at MAX_ROWS and queries are cancelled after QUERY_TIMEOUT_S.
"""

import logging
import threading
import time

import duckdb
from pydantic import BaseModel

from setup_db import DB_PATH

log = logging.getLogger("database")

MAX_ROWS = 50          # rows kept from a result; more would flood the LLM's context
MAX_CELL_CHARS = 100   # long text values are truncated by format_rows
QUERY_TIMEOUT_S = 30   # long-running queries are interrupted
# A text column is listed in data_notes if it has at most this many distinct
# values, none longer than MAX_CATEGORY_CHARS (which leaves out free-text comments)
MAX_CATEGORY_VALUES = 25
MAX_CATEGORY_CHARS = 30

if not DB_PATH.exists():
    raise FileNotFoundError(f"{DB_PATH} not found. Create it with: python setup_db.py")

# One shared read-only connection; each call works on its own cursor
_con = duckdb.connect(str(DB_PATH), read_only=True)


class QueryResult(BaseModel):
    """What running one query gave: rows, or an error. Never raised, always returned."""
    columns: list[str] = []
    rows: list[list] = []      # at most MAX_ROWS
    truncated: bool = False    # more than MAX_ROWS rows existed
    error: str | None = None   # rejected, failed or timed out
    db_ms: int = 0


# --- schema and data, for the prompt ----------------------------------------

def _table_names(cur) -> list[str]:
    return [name for (name,) in cur.execute("SHOW TABLES").fetchall()]


def _columns(cur, table: str) -> list[tuple[str, str]]:
    """(name, type) for each column of a table."""
    return [(col[0], col[1]) for col in cur.execute(f'DESCRIBE "{table}"').fetchall()]


def schema_summary() -> str:
    """One line per table, with column names and types."""
    cur = _con.cursor()
    return "\n".join(
        f"{table}: " + ", ".join(f"{name} {type_}" for name, type_ in _columns(cur, table))
        for table in _table_names(cur)
    )


def data_notes() -> str:
    """Facts about the data the schema doesn't show, read from the database:
    every value of each text column with few distinct values (so the model
    doesn't guess 'Germany' for 'GERMANY'), and each date column's range."""
    cur = _con.cursor()
    lines = []
    for table in _table_names(cur):
        for name, type_ in _columns(cur, table):
            if type_ == "DATE":
                low, high = cur.execute(f'SELECT MIN("{name}"), MAX("{name}") FROM "{table}"').fetchone()
                lines.append(f"{table}.{name}: {low} to {high}")
            elif type_ == "VARCHAR":
                distinct, longest = cur.execute(
                    f'SELECT COUNT(DISTINCT "{name}"), MAX(LENGTH("{name}")) FROM "{table}"').fetchone()
                if distinct <= MAX_CATEGORY_VALUES and longest <= MAX_CATEGORY_CHARS:
                    values = [v for (v,) in cur.execute(
                        f'SELECT DISTINCT "{name}" FROM "{table}" ORDER BY 1').fetchall()]
                    lines.append(f"{table}.{name}: " + ", ".join(values))
    return "\n".join(lines)


# --- running queries ----------------------------------------------------------

def _rejection(sql: str) -> str | None:
    """Why the query isn't allowed to run, or None if it's a single SELECT."""
    try:
        statements = duckdb.extract_statements(sql)
    except duckdb.Error as e:
        return f"SQL syntax error: {e}"
    if len(statements) != 1:
        return f"expected exactly one SQL statement, got {len(statements)}"
    if statements[0].type != duckdb.StatementType.SELECT:
        return f"only SELECT queries are allowed (got {statements[0].type.name})"
    return None


def execute_select(sql: str) -> QueryResult:
    """Run one read-only SELECT. Problems come back as QueryResult.error, never as exceptions."""
    rejection = _rejection(sql)
    if rejection:
        log.warning("sql_rejected", extra={"error": rejection})
        return QueryResult(error=rejection)

    cur = _con.cursor()
    # Cancel the query if it runs too long
    timer = threading.Timer(QUERY_TIMEOUT_S, cur.interrupt)
    timer.start()
    start = time.perf_counter()
    try:
        result = cur.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchmany(MAX_ROWS + 1)
    except duckdb.InterruptException:
        log.warning("sql_timeout", extra={"timeout_s": QUERY_TIMEOUT_S})
        return QueryResult(error=f"query cancelled after {QUERY_TIMEOUT_S}s")
    except duckdb.Error as e:
        log.warning("sql_failed", extra={"error_type": type(e).__name__, "error": str(e)})
        # str(e) already names the kind of error ("Binder Error: ...")
        return QueryResult(error=str(e))
    finally:
        timer.cancel()

    db_ms = round((time.perf_counter() - start) * 1000)
    truncated = len(rows) > MAX_ROWS
    rows = [list(row) for row in rows[:MAX_ROWS]]
    log.info("sql_executed", extra={"db_ms": db_ms, "columns": len(columns),
                                    "rows_returned": len(rows), "truncated": truncated})
    return QueryResult(columns=columns, rows=rows, truncated=truncated, db_ms=db_ms)


# --- rendering ----------------------------------------------------------------

def format_rows(columns: list[str], rows: list[list]) -> str:
    """Rows as a compact pipe-separated table an LLM can read."""
    def cell(value) -> str:
        text = "NULL" if value is None else str(value)
        return text if len(text) <= MAX_CELL_CHARS else text[:MAX_CELL_CHARS] + "..."

    lines = [" | ".join(columns)]
    lines += [" | ".join(cell(v) for v in row) for row in rows]
    return "\n".join(lines)
