"""The eval command. Run from the project root:

    python -m evals run                     # score the agent on the graded tiers
    python -m evals run --repeats 3         # each question 3 times
    python -m evals run --tiers natural     # one tier only (see evals/README.md)
    python -m evals run --ids c01,n03       # specific questions
    python -m evals regrade <results file>  # re-score a saved run with the current grader

Checks of the grader and the dataset themselves are tests:

    python -m unittest discover -s evals/tests -t .

run: every log event of a question attempt is tagged with run_id "<id>-r<repeat>"
(e.g. c02-r1), which is also stored in its result line. The console shows
WARNING and above by default, so the progress lines stay readable; set
LOG_LEVEL=INFO to watch every LLM and tool call. logs/agent.jsonl always has everything.

regrade: the results file keeps the SQL the agent ran, so a fix to the grader or
to a reference query can be applied to an old run without calling the LLM.
Prints every attempt whose outcome changed and saves the re-scored run as
<name>.regraded.jsonl; its meta line keeps the original run's details and adds
a "regraded" entry with the grader's git version and dataset hash.
"""

import argparse
import logging
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from evals import results
from evals.dataset import DEFAULT_TIERS, dataset_hash, load_questions
from evals.grader import COMPARED_OUTCOMES, grade

log = logging.getLogger("evals")


def run(args) -> None:
    # Imported here: loading the agent builds the LLM client, which regrade doesn't need
    from evals import agent_adapter
    from log_config import run_context, setup_logging
    from setup_db import db_info
    from tracing import setup_tracing

    setup_logging(console_level=os.environ.get("LOG_LEVEL", "WARNING"))
    setup_tracing("text-to-sql-evals")

    questions = load_questions(args.ids.split(",") if args.ids else None,
                               args.tiers.split(",") if args.tiers else None)
    ungradable = [q["id"] for q in questions if "reference_sql" not in q]
    if ungradable:
        # Ambiguous questions are graded per reading after a clarification, which isn't built yet
        raise SystemExit(f"Can't grade yet (no single reference_sql): {', '.join(ungradable)}")

    meta = {
        "type": "meta",
        "started_at": datetime.now().isoformat(timespec="seconds"),
        **agent_adapter.describe(),
        "git": results.git_version(),
        # Scores are only comparable on the same questions
        "dataset_hash": dataset_hash(),
        # The database isn't in git and can be rebuilt at another scale factor,
        # which changes every count and sum, so record which one was used
        "db": db_info(),
        "repeats": args.repeats,
        "question_ids": [q["id"] for q in questions],
    }
    out_path = results.new_results_path()
    print(f"Running {len(questions)} question(s) x {args.repeats} on {meta['provider']}/{meta['model']} "
          f"(prompt {meta['prompt_hash']}, dataset {meta['dataset_hash']}, git {meta['git']})")
    print(f"Saving to {out_path}\n")
    log.info("eval_start", extra={**{k: v for k, v in meta.items() if k != "type"}, "results_file": str(out_path)})

    records = []
    with open(out_path, "w", encoding="utf-8") as out:
        results.write_line(out, meta)
        for repeat in range(1, args.repeats + 1):
            for q in questions:
                # Readable run_id, so the log file can be filtered by question attempt
                with run_context(f"{q['id']}-r{repeat}") as run_id:
                    log.info("question_start", extra={"question_id": q["id"], "repeat": repeat,
                                                      "question": q["question"]})
                    agent_run = agent_adapter.run_agent(q["question"])
                    outcome, reason = grade(q, agent_run)
                    log.info("question_end", extra={"question_id": q["id"], "outcome": outcome, "reason": reason})
                record = results.result_record(q, run_id, repeat, outcome, reason, agent_run)
                records.append(record)
                results.write_line(out, record)

                mark = "✓" if outcome == "pass" else "✗"
                fallback_note = " [fallback]" if meta.get("fallback_model") in agent_run["models"] else ""
                print(f"{mark} {q['id']:<5} run {repeat}  {outcome:<16} "
                      f"{agent_run['tool_calls']:>2} tools  {agent_run['latency_s']:>6.1f}s  {reason[:70]}{fallback_note}")
                time.sleep(args.pause)

    passed = sum(r["outcome"] == "pass" for r in records)
    log.info("eval_end", extra={"passed": passed, "total": len(records),
                                "accuracy": round(passed / len(records), 3), "results_file": str(out_path)})
    results.print_summary(meta, records)
    print(f"\nFull results: {out_path}")
    print(f"Logs: logs/agent.jsonl (filter by run_id, e.g. \"{records[0]['run_id']}\")")


def regrade(args) -> None:
    logging.disable(logging.INFO)  # the grader logs every comparison at INFO
    meta, records = results.read(args.results_file)
    if meta.get("dataset_hash") != dataset_hash():
        # Questions are matched by id, so an edited reference query is picked up, which may be the point
        print(f"NOTE: the dataset changed since this run ({meta.get('dataset_hash')} -> {dataset_hash()}); "
              "using the current reference queries")
    questions = {q["id"]: q for q in load_questions(ids=sorted({r["id"] for r in records}))}

    changes = Counter()
    for r in records:
        if r["outcome"] not in COMPARED_OUTCOMES:
            continue
        # Result lines leave out the run's status; only runs with status "ok" reach these outcomes
        outcome, reason = grade(questions[r["id"]], {"status": "ok", **r})
        if outcome != r["outcome"]:
            changes[(r["outcome"], outcome)] += 1
            print(f"{r['run_id']:<8} {r['outcome']} -> {outcome}: {reason[:90]}")
        r["outcome"], r["reason"] = outcome, reason

    print("No outcomes changed." if not changes else
          "\n".join(f"  {n} x {before} -> {after}" for (before, after), n in changes.items()))
    results.print_summary(meta, records)

    meta["regraded"] = {
        "at": datetime.now().isoformat(timespec="seconds"),
        "grader_git": results.git_version(),
        "dataset_hash": dataset_hash(),
    }
    out_path = args.results_file.with_name(args.results_file.stem + ".regraded.jsonl")
    with open(out_path, "w", encoding="utf-8") as out:
        for line in [meta, *records]:
            results.write_line(out, line)
    print(f"\nSaved to {out_path}")


def main():
    # Windows consoles default to cp1252, which can't print the summary's ✓ and ·
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m evals", description="Text-to-SQL evals.")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("run", help="Run the agent on the dataset and score it")
    p.add_argument("--ids", help="Comma-separated question ids to run (overrides --tiers)")
    p.add_argument("--tiers", help=f"Comma-separated tiers to run (default: {','.join(DEFAULT_TIERS)})")
    p.add_argument("--repeats", type=int, default=1, help="Runs per question (default: 1)")
    p.add_argument("--pause", type=float, default=2.0,
                   help="Seconds to wait between questions, to ease provider rate limits (default: 2)")
    p.set_defaults(func=run)

    p = commands.add_parser("regrade", help="Re-score a saved run with the current grader")
    p.add_argument("results_file", type=Path)
    p.set_defaults(func=regrade)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
