"""Loading the eval dataset (evals/questions.jsonl). The format is described in evals/README.md."""

import hashlib
import json
from pathlib import Path

DATASET = Path("evals") / "questions.jsonl"

TIERS = ("precise", "natural", "ambiguous")
# Ambiguous questions need the agent to ask a clarifying question first, which
# the current agent can't do, so they aren't graded by default yet
DEFAULT_TIERS = ("precise", "natural")


def load_questions(ids: list[str] | None = None, tiers: list[str] | None = None) -> list[dict]:
    """The questions with the given ids, or else all questions in the given tiers."""
    with open(DATASET, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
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
