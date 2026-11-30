"""The grader: is the agent's answer to a question right?

grade() turns one agent run into an outcome ("pass" or a failure category).
For runs that produced SQL it calls execution_match(), the execution-accuracy
check: does the agent's SQL return the same data as the reference query?

Matching rules:
  - Both queries are run in full on a read-only connection, with a timeout and
    a row cap so a runaway agent query can't stall the eval.
  - Numbers match if they are equal within a small relative tolerance (DOUBLE
    vs DECIMAL arithmetic differs in the last digits), or if the agent's value
    is exactly the reference rounded for display, keeping at least 3 significant
    figures. So 4.00 matches 4.0038, but 4 doesn't (an integer division would
    look like that), 0.0500 doesn't match 0.0501, and 0.25 doesn't match 0.2469.
  - Dates are compared as ISO strings; other values must be equal. Column names
    are ignored.
  - Lenient columns: every reference column must appear somewhere in the agent's
    result (in any position); extra agent columns are allowed.
  - Row count must match exactly, so a missing LIMIT or a wrong filter fails.
  - Rows are compared as a multiset, or as an ordered list when ordered=True.
"""

import datetime
import decimal
import logging
import math
import threading

import duckdb

from setup_db import DB_PATH

log = logging.getLogger("evals.grader")

# Outcomes decided by comparing the agent's SQL with the reference, so a grader
# change can flip them (regrade re-scores these). The others (recursion_limit,
# api_error, sql_error, no_sql) don't depend on the grader
COMPARED_OUTCOMES = ("pass", "wrong_result")

# Relative difference allowed between two numbers that should be equal
REL_TOLERANCE = 1e-6
# A value rounded for display must keep at least this many significant figures
MIN_ROUNDED_SIG_FIGS = 3
# Most decimal places tried when checking whether a float was rounded for display
MAX_DISPLAY_DECIMALS = 6
GRADE_TIMEOUT_S = 60
MAX_GRADE_ROWS = 100_000
# Above this many rows, skip the slower row-by-row pairing fallback
MAX_PAIRING_ROWS = 2_000

_con = duckdb.connect(str(DB_PATH), read_only=True)


class ResultTooLarge(Exception):
    pass


# --- values -------------------------------------------------------------------

def _is_number(value) -> bool:
    return isinstance(value, (int, float, decimal.Decimal)) and not isinstance(value, bool)


def _normalize(value):
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    return value


def _candidate_places(value) -> range | list[int]:
    """Decimal places the agent may have rounded to. An int or DECIMAL value
    carries its scale; a float doesn't (ROUND(x, 2) = 4.00 comes back as 4.0), so try them all."""
    if isinstance(value, int):
        return [0]
    if isinstance(value, decimal.Decimal):
        exponent = value.as_tuple().exponent
        return [max(0, -exponent)] if isinstance(exponent, int) else []
    return range(MAX_DISPLAY_DECIMALS + 1)


def _is_rounding_of(agent, ref: float) -> bool:
    """Is agent the reference rounded to some number of decimals, keeping enough significant figures?"""
    a = float(agent)
    if ref == 0 or not math.isfinite(ref) or not math.isfinite(a):
        return False
    leading = math.floor(math.log10(abs(ref)))  # position of the first significant digit
    for places in _candidate_places(agent):
        if leading + 1 + places < MIN_ROUNDED_SIG_FIGS:
            continue  # rounding this coarsely would hide wrong answers (4 for 4.0038)
        rounded = float(decimal.Decimal(repr(ref)).quantize(decimal.Decimal(1).scaleb(-places),
                                                            rounding=decimal.ROUND_HALF_UP))
        if abs(rounded - a) <= REL_TOLERANCE * max(abs(a), 1e-9):
            return True
    return False


def _numbers_close(agent, ref) -> bool:
    a, r = float(agent), float(ref)
    if a == r:
        return True
    if math.isnan(a) or math.isnan(r):
        return False
    if abs(a - r) <= REL_TOLERANCE * max(abs(r), 1e-9):
        return True
    return _is_rounding_of(agent, r)


def _close(agent, ref) -> bool:
    if _is_number(agent) and _is_number(ref):
        return _numbers_close(agent, ref)
    return agent == ref


def _sort_key(value):
    """Orders a column's values; None first, then numbers, then everything else as text."""
    if value is None:
        return (0, 0.0, "")
    if _is_number(value):
        return (1, float(value), "")
    return (2, 0.0, str(value))


# --- rows and columns -----------------------------------------------------------

def _rows_close(a: tuple, r: tuple) -> bool:
    return all(_close(x, y) for x, y in zip(a, r))


def _same(agent: list, ref: list, ordered: bool, rows: bool = False) -> bool:
    """Do two lists (of values, or of rows when rows=True) match, in order or as multisets?"""
    if len(agent) != len(ref):
        return False
    match = _rows_close if rows else _close
    if ordered:
        return all(match(a, r) for a, r in zip(agent, ref))
    key = (lambda row: tuple(_sort_key(v) for v in row)) if rows else _sort_key
    if all(match(a, r) for a, r in zip(sorted(agent, key=key), sorted(ref, key=key))):
        return True
    # Sorting can misalign rows when rounding makes the agent's sort keys tie,
    # so fall back to pairing each reference row with any unused matching agent row
    if not rows or len(ref) > MAX_PAIRING_ROWS:
        return False
    unused = list(agent)
    for r in ref:
        for i, a in enumerate(unused):
            if match(a, r):
                del unused[i]
                break
        else:
            return False
    return True


def _run(sql: str) -> tuple[list[str], list[tuple]]:
    cur = _con.cursor()
    timer = threading.Timer(GRADE_TIMEOUT_S, cur.interrupt)
    timer.start()
    try:
        result = cur.execute(sql)
        columns = [d[0] for d in result.description]
        raw = result.fetchmany(MAX_GRADE_ROWS + 1)
    finally:
        timer.cancel()
    if len(raw) > MAX_GRADE_ROWS:
        raise ResultTooLarge(f"more than {MAX_GRADE_ROWS:,} rows")
    return columns, [tuple(_normalize(v) for v in row) for row in raw]


def _column_mappings(agent_rows, ref_rows, ordered):
    """Yield every way to assign each reference column to a distinct agent column
    whose values match it, as a tuple of agent column indexes in reference order."""
    agent_cols = list(zip(*agent_rows))
    ref_cols = list(zip(*ref_rows))
    candidates = [
        [i for i, a_col in enumerate(agent_cols) if _same(list(a_col), list(r_col), ordered)]
        for r_col in ref_cols
    ]

    def assign(j, used):
        if j == len(candidates):
            yield ()
            return
        for i in candidates[j]:
            if i not in used:
                for rest in assign(j + 1, used | {i}):
                    yield (i, *rest)

    return candidates, assign(0, frozenset())


# --- entry points ---------------------------------------------------------------

def grade(question: dict, run: dict) -> tuple[str, str]:
    """Return (outcome, reason) for one agent run (see agent_adapter.run_agent for its fields).
    outcome is "pass" or a failure category."""
    if run["status"] == "recursion_limit":
        return "recursion_limit", run["error"]
    if run["status"] == "error":
        return "api_error", run["error"]
    if run["sql"] is None:
        if run["sql_attempts"]:
            return "sql_error", "every run_sql attempt failed"
        return "no_sql", "agent answered without running a query"
    matched, reason = execution_match(run["sql"], question["reference_sql"], question["ordered"])
    return ("pass" if matched else "wrong_result"), reason


def execution_match(agent_sql: str | None, reference_sql: str, ordered: bool = False) -> tuple[bool, str]:
    """Compare the results of the agent's SQL and the reference SQL.

    Returns (matched, reason); reason explains a mismatch, or is "match".
    """
    # Filled in by _compare with whatever it got to see (row and column counts)
    shape: dict = {}
    matched, reason = _compare(agent_sql, reference_sql, ordered, shape)
    log.info("compare_result", extra={"matched": matched, "reason": reason, "ordered": ordered, **shape})
    log.debug("compare_sql", extra={"agent_sql": agent_sql, "reference_sql": reference_sql})
    return matched, reason


def _compare(agent_sql, reference_sql, ordered, shape: dict) -> tuple[bool, str]:
    if not agent_sql:
        return False, "no SQL to compare"

    ref_names, ref_rows = _run(reference_sql)  # a broken reference is a dataset bug, so let it raise
    shape.update(ref_rows=len(ref_rows), ref_cols=len(ref_names))
    try:
        agent_names, agent_rows = _run(agent_sql)
    except duckdb.InterruptException:
        return False, f"agent SQL timed out after {GRADE_TIMEOUT_S}s when graded"
    except ResultTooLarge as e:
        return False, f"agent result too large to grade ({e})"
    except duckdb.Error as e:
        return False, f"agent SQL failed: {e}"
    shape.update(agent_rows=len(agent_rows), agent_cols=len(agent_names))

    if len(agent_rows) != len(ref_rows):
        return False, f"row count differs: agent {len(agent_rows)} vs reference {len(ref_rows)}"
    if not ref_rows:
        return True, "match (both empty)"

    n_agent_cols, n_ref_cols = len(agent_rows[0]), len(ref_rows[0])
    if n_agent_cols < n_ref_cols:
        return False, f"too few columns: agent {n_agent_cols} vs reference {n_ref_cols}"

    candidates, mappings = _column_mappings(agent_rows, ref_rows, ordered)
    missing = [j for j, c in enumerate(candidates) if not c]
    if missing:
        # When ordered, retry unordered to tell "wrong order" apart from "wrong values"
        if ordered and not [j for j, c in enumerate(_column_mappings(agent_rows, ref_rows, False)[0]) if not c]:
            return False, "same values but wrong row order"
        names = ", ".join(ref_names[j] for j in missing)
        return False, f"no agent column matches reference column(s): {names} (values differ)"

    # Matching columns one at a time isn't enough: the values must also line up
    # in the same rows, so check each full assignment
    for mapping in mappings:
        projected = [tuple(row[i] for i in mapping) for row in agent_rows]
        if _same(projected, ref_rows, ordered, rows=True):
            return True, "match"
    return False, "each column matches on its own, but the rows don't line up"
