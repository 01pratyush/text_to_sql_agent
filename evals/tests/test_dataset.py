"""Tests for the eval dataset itself (questions.jsonl): run them after editing it,
or after rebuilding the database (another scale factor can empty a result or
make two readings of an ambiguous question agree).

Run from the project root with the other eval tests (needs the TPC-H database, no LLM calls):

    python -m unittest discover -s evals/tests -t .
"""

import logging
import unittest
from collections import Counter

from evals.dataset import all_questions, problems

logging.disable(logging.CRITICAL)


class Dataset(unittest.TestCase):
    def setUp(self):
        self.questions = all_questions()

    def test_ids_are_unique(self):
        dupes = [i for i, n in Counter(q.get("id") for q in self.questions).items() if n > 1]
        self.assertEqual(dupes, [], "duplicate ids")

    def test_every_question(self):
        # One subtest per question, so a failure names the question and every broken one is reported
        for q in self.questions:
            with self.subTest(id=q.get("id", "?")):
                self.assertEqual(problems(q), [])


if __name__ == "__main__":
    unittest.main()
