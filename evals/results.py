"""Results files: writing, reading and summarising them.

Each eval run is saved to evals/results/<timestamp>.jsonl:
  - line 1, "meta": what produced the scores (the agent's describe(), git
    version, dataset hash, database build, repeats, question ids)
  - then one "result" line per question attempt: the outcome, the reason,
    and everything run_agent reported (SQL attempts, answer, tokens, latency)

The summary reads only these lines, so it works the same for a fresh run
and for a re-graded one.
"""

import json
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from evals.dataset import TIERS

RESULTS_DIR = Path("evals") / "results"
DIFFICULTIES = ("easy", "medium", "hard")


def git_version() -> str:
    """Current commit, marked "-dirty" if there are uncommitted changes."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def new_results_path() -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}.jsonl"


def result_record(question: dict, run_id: str, repeat: int, outcome: str, reason: str, run: dict) -> dict:
    return {
        "type": "result",
        "id": question["id"],
        "run_id": run_id,
        "repeat": repeat,
        "tier": question["tier"],
        "difficulty": question["difficulty"],
        "source": question["source"],
        "outcome": outcome,
        "reason": reason,
        **{k: v for k, v in run.items() if k != "status"},
    }


def write_line(out, line: dict) -> None:
    """Append one line and flush, so a run stopped partway keeps what it has."""
    out.write(json.dumps(line, default=str) + "\n")
    out.flush()


def read(path: Path) -> tuple[dict, list[dict]]:
    """(meta, records) from a results file."""
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines[0], lines[1:]


def accuracy_line(records: list[dict]) -> str:
    passed = sum(r["outcome"] == "pass" for r in records)
    return f"Execution accuracy: {passed}/{len(records)} ({passed / len(records):.1%})"


def print_summary(meta: dict, records: list[dict]) -> None:
    total = len(records)
    print("\n" + accuracy_line(records))

    # The fallback model may score differently, so a mixed run isn't a clean result for the main model
    fallback = meta.get("fallback_model")
    fallback_runs = sum(fallback in r["models"] for r in records) if fallback else 0
    if fallback_runs:
        print(f"  WARNING: {fallback_runs}/{total} attempts used {fallback} for at least one call")

    for key, order in (("tier", TIERS), ("difficulty", DIFFICULTIES)):
        groups = defaultdict(lambda: [0, 0])
        for r in records:
            groups[r[key]][0] += r["outcome"] == "pass"
            groups[r[key]][1] += 1
        parts = [f"{g} {p}/{n}" for g, (p, n) in sorted(groups.items(),
                 key=lambda kv: order.index(kv[0]) if kv[0] in order else len(order))]
        print(f"  by {key}: " + " · ".join(parts))

    failures = Counter(r["outcome"] for r in records if r["outcome"] != "pass")
    if failures:
        print("  failures: " + ", ".join(f"{n} {kind}" for kind, n in failures.most_common()))

    avg = lambda key: sum(r[key] for r in records) / total
    print(f"  per question: {avg('tool_calls'):.1f} tool calls · {avg('llm_calls'):.1f} LLM calls · "
          f"{avg('input_tokens') + avg('output_tokens'):,.0f} tokens · {avg('latency_s'):.1f}s")
    if meta.get("requests_per_min"):
        print(f"  NOTE: latency includes waits from the {meta['requests_per_min']:g} requests/min throttle, "
              "so it isn't comparable across providers")

    # Per-question view; with --repeats this shows how consistent each question is
    print("\n  id    passed  outcomes")
    by_id = defaultdict(list)
    for r in records:
        by_id[r["id"]].append(r)
    for qid, runs in by_id.items():
        n_pass = sum(r["outcome"] == "pass" for r in runs)
        print(f"  {qid:<5} {n_pass}/{len(runs):<5} {', '.join(r['outcome'] for r in runs)}")
