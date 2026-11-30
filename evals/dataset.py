"""The eval dataset (evals/questions.jsonl): loading it and checking it.

The format and the rules for writing questions are in evals/README.md.
problems() is run on every question by evals/tests/test_dataset.py.
"""

import hashlib
import json
from itertools import combinations
from pathlib import Path

import duckdb

from evals.grader import execution_match
from setup_db import DB_PATH

DATASET = Path("evals") / "questions.jsonl"

TIERS = ("precise", "natural", "ambiguous")
# Ambiguous questions need the agent to ask a clarifying question first, which
# the current agent can't do, so they aren't graded by default yet
DEFAULT_TIERS = ("precise", "natural")

COMMON_FIELDS = {"id", "tier", "difficulty", "source", "question"}
GRADED_FIELDS = {"ordered", "reference_sql"}
READING_FIELDS = {"clarification", "ordered", "reference_sql"}


# --- loading ------------------------------------------------------------------

def all_questions() -> list[dict]:
    with open(DATASET, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_questions(ids: list[str] | None = None, tiers: list[str] | None = None) -> list[dict]:
    """The questions with the given ids, or else all questions in the given tiers."""
    questions = all_questions()
    if ids:
        unknown = set(ids) - {q["id"] for q in questions}
        if unknown:
            raise SystemExit(f"Unknown question ids: {', '.join(sorted(unknown))}")
        return [q for q in questions if q["id"] in ids]
    tiers = tiers or DEFAULT_TIERS
    unknown = set(tiers) - set(TIERS)
    if unknown:
        raise SystemExit(f"Unknown tiers: {', '.join(sorted(unknown))}. Choose from: {', '.join(TIERS)}")
    return [q for q in questions if q["tier"] in tiers]


def dataset_hash() -> str:
    """A short fingerprint of the dataset file: scores are only comparable on the same questions."""
    return hashlib.sha256(DATASET.read_bytes()).hexdigest()[:8]


# --- checking -----------------------------------------------------------------

_con = duckdb.connect(str(DB_PATH), read_only=True)


def _emptiness(sql: str) -> str | None:
    """Why the result is too empty to grade against, or None if it has data.

    An aggregate always returns a row, so a filter that matches nothing shows
    up as one row of 0 or NULL rather than as no rows."""
    rows = _con.cursor().execute(sql).fetchall()
    if not rows:
        return "returns no rows"
    if all(v in (0, None) for row in rows for v in row):
        return "returns only 0 or NULL"
    return None


def problems(q: dict) -> list[str]:
    """What's wrong with one question; empty if it's fine.

    Checks that it has the fields its tier needs, that every reference query
    runs and returns data, and that an ambiguous question's readings give
    different results (if two match, it isn't really ambiguous).

    Not checked: ties at a LIMIT boundary or within an ordered result. Check
    those by hand when adding a "top N" question (run it with LIMIT N+1).
    """
    found = []
    missing = COMMON_FIELDS - q.keys()
    if missing:
        return [f"missing fields: {', '.join(sorted(missing))}"]
    if q["tier"] not in TIERS:
        return [f"unknown tier '{q['tier']}'"]

    if q["tier"] == "ambiguous":
        if "ambiguity" not in q:
            found.append("missing field: ambiguity")
        readings = q.get("readings", [])
        if len(readings) < 2:
            return found + ["an ambiguous question needs at least 2 readings"]
        for i, r in enumerate(readings):
            if READING_FIELDS - r.keys():
                found.append(f"reading {i} missing: {', '.join(sorted(READING_FIELDS - r.keys()))}")
        queries = [(f"reading {i}", r["reference_sql"]) for i, r in enumerate(readings) if "reference_sql" in r]
    else:
        missing = GRADED_FIELDS - q.keys()
        if missing:
            return [f"missing fields: {', '.join(sorted(missing))}"]
        if q["tier"] == "natural" and "conventions" not in q:
            found.append("missing field: conventions")
        queries = [("reference", q["reference_sql"])]

    for label, sql in queries:
        try:
            empty = _emptiness(sql)
            if empty:
                found.append(f"{label} {empty}")
        except duckdb.Error as e:
            found.append(f"{label} fails: {e}")

    if q["tier"] == "ambiguous" and not found:
        for (i, a), (j, b) in combinations(enumerate(readings), 2):
            # Either direction matching means one reading's answer would pass for the other
            if execution_match(a["reference_sql"], b["reference_sql"], b["ordered"])[0] or \
               execution_match(b["reference_sql"], a["reference_sql"], a["ordered"])[0]:
                found.append(f"readings {i} and {j} give the same result")
    return found
