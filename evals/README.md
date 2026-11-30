# Evals

The agent is scored by **execution accuracy**: its SQL is run and the result is compared with the result of a reference query (see `grader.py` for the matching rules).

```
python -m evals run --repeats 3             # score the agent on the graded tiers
python -m evals run --tiers natural         # one tier only
python -m evals run --ids c01,n03           # specific questions
python -m evals regrade evals/results/<file>.jsonl   # re-score a saved run with the current grader
python -m unittest discover -s evals/tests -t .     # test the grader and the dataset (no LLM calls)
```

Run the tests after editing `questions.jsonl`, changing `grader.py`, or rebuilding the database. After a grader change, also re-grade the latest baseline: a grader change that flips outcomes should be explained before any agent change is compared against that baseline.

Each run is saved to `evals/results/<timestamp>.jsonl`. Its first line records what produced the scores: the agent and model, prompt hash, git commit, database build and `dataset_hash`. Scores are only comparable between runs with the same `dataset_hash`.

## Layout

| File | Job |
|---|---|
| `questions.jsonl` | The questions and their reference queries |
| `dataset.py` | Load questions; `problems()` checks one question |
| `grader.py` | Is an answer right? `grade()` gives a run's outcome, `execution_match()` compares results |
| `agent_adapter.py` | The only file that knows about the agent: runs it on one question, describes its version |
| `results.py` | Results files: write, read, summarise |
| `__main__.py` | The `python -m evals` command: `run` and `regrade` |
| `tests/` | Tests of the grader and of the dataset |

## Tiers

| Tier | Ids | What it tests | Graded |
|---|---|---|---|
| `precise` | `c*`, `t*` | Writing correct SQL: the question states every definition, filter and output column. `t*` are adapted from the official TPC-H queries. | Yes |
| `natural` | `n*` | Understanding a question phrased the way a business user would ask it. The answer depends on the [conventions](#conventions) below, not on definitions in the question. | Yes |
| `ambiguous` | `a*` | Asking for clarification: reasonable readings of the question give different answers. | Not yet (needs the clarification step) |

The precise and natural tiers are also the "should not ask" cases for clarification: an agent that asks about them is being too cautious.

## Format

One JSON object per line in `questions.jsonl`.

All questions have `id`, `tier`, `difficulty` (easy / medium / hard), `source` (`custom` or `tpch_qN`) and `question`.

Precise and natural questions add:
- `reference_sql`: a query that returns the correct answer.
- `ordered`: whether row order matters (true only when the question asks for a ranking or sort).
- `conventions` (natural only): the convention names below that the answer depends on. An empty list means the question needs none.

Ambiguous questions add:
- `ambiguity`: what is unclear.
- `readings`: two or more interpretations, each with `clarification` (what the user would answer if asked), `reference_sql` and `ordered`.

## Writing reference queries

- **Select only the columns the question asks for.** Extra columns in the agent's result are allowed, missing ones fail, so a minimal reference is the fairest one. For "which supplier...", select the name, not the name and the revenue.
- **Avoid ties.** If two rows tie at a `LIMIT` boundary or inside an ordered result, the correct answer depends on how the database breaks ties. Run the query with `LIMIT N+1` to check. The current data has many ties in part retail prices and per-customer order counts.
- **Avoid formats with more than one correct answer** unless the question pins one down. For example, a fraction vs a percentage, or a month number vs a date.
- Run the tests after any edit. `tests/test_dataset.py` checks the fields, runs every reference query, and confirms that the readings of each ambiguous question really give different results.

## Conventions

Business definitions the natural tier assumes. A question that depends on one of these isn't ambiguous: the agent is expected to know it. These are also what the agent's glossary must cover.

| Name | Meaning |
|---|---|
| `revenue` | `SUM(l_extendedprice * (1 - l_discount))` over line items: after discount, before tax. Not `o_totalprice`. "Sales" means revenue. |
| `sale_date` | When revenue or orders are filtered or grouped by time, use the order date (`o_orderdate`), not the ship or receipt date. |
| `late_lineitem` | A line item is late when it was received after its commit date: `l_receiptdate > l_commitdate`. |
| `returned` | A line item was returned when `l_returnflag = 'R'`. |
