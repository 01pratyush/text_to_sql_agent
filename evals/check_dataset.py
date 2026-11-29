"""Check the eval dataset itself, before any agent runs on it.

Run from the project root after editing evals/questions.jsonl:

    python -m evals.check_dataset

Checks:
  - Every question has the fields its tier needs (see evals/README.md).
  - Every reference query runs and returns data (not no rows, and not only 0 or NULL).
  - Each ambiguous question's readings give different results; if two readings
    match, the question isn't really ambiguous.

Not checked: ties at a LIMIT boundary or within an ordered result, which make
the reference answer depend on how the database breaks ties. Check those by
hand when adding a "top N" question (run it with LIMIT N+1).
"""

import json
import sys
from itertools import combinations

import duckdb

from evals.compare import execution_match
from evals.dataset import DATASET, TIERS
from setup_db import DB_PATH

COMMON_FIELDS = {"id", "tier", "difficulty", "source", "question"}
GRADED_FIELDS = {"ordered", "reference_sql"}
READING_FIELDS = {"clarification", "ordered", "reference_sql"}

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


def check(q: dict) -> list[str]:
    """Problems found in one question; empty if it's fine."""
    problems = []
    missing = COMMON_FIELDS - q.keys()
    if missing:
        return [f"missing fields: {', '.join(sorted(missing))}"]
    if q["tier"] not in TIERS:
        return [f"unknown tier '{q['tier']}'"]

    if q["tier"] == "ambiguous":
        if "ambiguity" not in q:
            problems.append("missing field: ambiguity")
        readings = q.get("readings", [])
        if len(readings) < 2:
            return problems + ["an ambiguous question needs at least 2 readings"]
        for i, r in enumerate(readings):
            if READING_FIELDS - r.keys():
                problems.append(f"reading {i} missing: {', '.join(sorted(READING_FIELDS - r.keys()))}")
        queries = [(f"reading {i}", r["reference_sql"]) for i, r in enumerate(readings) if "reference_sql" in r]
    else:
        missing = GRADED_FIELDS - q.keys()
        if missing:
            return [f"missing fields: {', '.join(sorted(missing))}"]
        if q["tier"] == "natural" and "conventions" not in q:
            problems.append("missing field: conventions")
        queries = [("reference", q["reference_sql"])]

    for label, sql in queries:
        try:
            empty = _emptiness(sql)
            if empty:
                problems.append(f"{label} {empty}")
        except duckdb.Error as e:
            problems.append(f"{label} fails: {e}")

    if q["tier"] == "ambiguous" and not problems:
        for (i, a), (j, b) in combinations(enumerate(readings), 2):
            # Either direction matching means one reading's answer would pass for the other
            if execution_match(a["reference_sql"], b["reference_sql"], b["ordered"])[0] or \
               execution_match(b["reference_sql"], a["reference_sql"], a["ordered"])[0]:
                problems.append(f"readings {i} and {j} give the same result")
    return problems


def main():
    with open(DATASET, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]

    failed = 0
    ids = [q.get("id") for q in questions]
    for qid in sorted({i for i in ids if ids.count(i) > 1}):
        print(f"✗ {qid}: duplicate id")
        failed += 1
    for q in questions:
        problems = check(q)
        if problems:
            failed += 1
            for p in problems:
                print(f"✗ {q.get('id', '?')}: {p}")

    by_tier = {t: sum(q.get("tier") == t for q in questions) for t in TIERS}
    print(f"\n{len(questions)} questions (" + ", ".join(f"{n} {t}" for t, n in by_tier.items()) + ")")
    if failed:
        print(f"{failed} with problems")
        sys.exit(1)
    print("All OK")


if __name__ == "__main__":
    main()
