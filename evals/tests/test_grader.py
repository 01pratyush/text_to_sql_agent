"""Tests for the grader (grader.py): cases where the right verdict is known.

Run from the project root with the other eval tests (needs the TPC-H database, no LLM calls):

    python -m unittest discover -s evals/tests -t .
"""

import decimal
import logging
import unittest

from evals import grader
from evals.grader import _numbers_close, execution_match

logging.disable(logging.CRITICAL)

REV = "l_extendedprice * (1 - l_discount)"
REVENUE_BY_YEAR = f"SELECT YEAR(o_orderdate) AS y, SUM({REV}) AS revenue FROM orders JOIN lineitem ON l_orderkey = o_orderkey GROUP BY y"
RETURNED_FRACTION = "SELECT AVG(CASE WHEN l_returnflag = 'R' THEN 1 ELSE 0 END) FROM lineitem"  # 0.2469...
LINE_ITEMS_PER_ORDER = "SELECT AVG(n) FROM (SELECT COUNT(*) AS n FROM lineitem GROUP BY l_orderkey)"  # 4.0038...


class NumberMatching(unittest.TestCase):
    def test_equal_and_float_noise(self):
        self.assertTrue(_numbers_close(596, 596.0))
        self.assertTrue(_numbers_close(0.30000000000000004, decimal.Decimal("0.3")))
        self.assertTrue(_numbers_close(3124626834.638 * (1 + 1e-12), decimal.Decimal("3124626834.6380")))

    def test_display_rounding_accepted(self):
        self.assertTrue(_numbers_close(4.0, 4.0038133))                      # ROUND(x, 2) as DOUBLE
        self.assertTrue(_numbers_close(decimal.Decimal("4.00"), 4.0038133))  # ROUND(x, 2) as DECIMAL
        self.assertTrue(_numbers_close(0.247, 0.2469329))
        self.assertTrue(_numbers_close(4466.59, 4466.587385))
        self.assertTrue(_numbers_close(3124626835, decimal.Decimal("3124626834.6380")))

    def test_close_but_wrong_rejected(self):
        self.assertFalse(_numbers_close(0.2512, 0.2469329))
        self.assertFalse(_numbers_close(0.049971, 0.050078))
        self.assertFalse(_numbers_close(decimal.Decimal("0.0500"), 0.050078))
        self.assertFalse(_numbers_close(597, 596))

    def test_rounding_too_coarse_rejected(self):
        self.assertFalse(_numbers_close(4, 4.0038133))      # looks like integer division
        self.assertFalse(_numbers_close(0.25, 0.2469329))   # 2 significant figures
        self.assertFalse(_numbers_close(0.0, 0.2469329))

    def test_rounding_must_be_exact(self):
        self.assertFalse(_numbers_close(4.01, 4.0038133))   # 2 decimals, but not 4.0038 rounded


class ExecutionMatch(unittest.TestCase):
    def assertMatch(self, agent_sql, reference_sql, ordered=False):
        matched, reason = execution_match(agent_sql, reference_sql, ordered)
        self.assertTrue(matched, reason)

    def assertNoMatch(self, agent_sql, reference_sql, ordered=False, reason_contains=""):
        matched, reason = execution_match(agent_sql, reference_sql, ordered)
        self.assertFalse(matched, "expected a mismatch")
        self.assertIn(reason_contains, reason)

    def test_same_query(self):
        self.assertMatch(REVENUE_BY_YEAR, REVENUE_BY_YEAR)

    def test_extra_columns_and_other_order_allowed(self):
        self.assertMatch(f"SELECT SUM({REV}) AS r, COUNT(*) AS n, YEAR(o_orderdate) AS y "
                         "FROM orders JOIN lineitem ON l_orderkey = o_orderkey GROUP BY y ORDER BY y DESC",
                         REVENUE_BY_YEAR)

    def test_double_arithmetic_matches_decimal(self):
        self.assertMatch(f"SELECT YEAR(o_orderdate) AS y, SUM(CAST(l_extendedprice AS DOUBLE) * (1 - CAST(l_discount AS DOUBLE))) "
                         "FROM orders JOIN lineitem ON l_orderkey = o_orderkey GROUP BY y", REVENUE_BY_YEAR)

    def test_rounded_answer_matches(self):
        self.assertMatch(f"SELECT ROUND(({LINE_ITEMS_PER_ORDER}), 2)", LINE_ITEMS_PER_ORDER)
        self.assertMatch(f"SELECT YEAR(o_orderdate) AS y, ROUND(SUM({REV}), 2) "
                         "FROM orders JOIN lineitem ON l_orderkey = o_orderkey GROUP BY y", REVENUE_BY_YEAR)

    def test_wrong_small_number_fails(self):
        self.assertNoMatch("SELECT 0.2512", RETURNED_FRACTION, reason_contains="values differ")
        self.assertNoMatch("SELECT AVG(l_discount) FROM lineitem WHERE l_shipmode = 'AIR'",
                           "SELECT AVG(l_discount) FROM lineitem", reason_contains="values differ")

    def test_percent_for_fraction_fails(self):
        self.assertNoMatch(f"SELECT 100 * ({RETURNED_FRACTION})", RETURNED_FRACTION)

    def test_row_count_and_order(self):
        ref = "SELECT n_name FROM nation ORDER BY n_name LIMIT 5"
        self.assertNoMatch("SELECT n_name FROM nation ORDER BY n_name LIMIT 6", ref, reason_contains="row count")
        self.assertNoMatch("SELECT * FROM (SELECT n_name FROM nation ORDER BY n_name LIMIT 5) ORDER BY n_name DESC",
                           ref, ordered=True, reason_contains="wrong row order")
        self.assertMatch("SELECT * FROM (SELECT n_name FROM nation ORDER BY n_name LIMIT 5) ORDER BY n_name DESC", ref)

    def test_columns_must_line_up_in_rows(self):
        # Each column matches on its own, but the pairs are shuffled
        ref = "SELECT n_name, n_nationkey FROM nation"
        self.assertNoMatch("SELECT n_name, (n_nationkey + 1) % 25 FROM nation", ref, reason_contains="don't line up")

    def test_rounding_ties_in_sort_still_pair_rows(self):
        # Rounding makes the agent's first column tie, so sorting alone misaligns rows
        # (sorted, the agent's rows are a, b but the reference's are b, a)
        ref = "SELECT * FROM (VALUES (1.0039, 'b'), (1.0041, 'a')) t(x, y)"
        self.assertMatch("SELECT * FROM (VALUES (1.00, 'a'), (1.00, 'b')) t(x, y)", ref)
        self.assertNoMatch("SELECT * FROM (VALUES (1.00, 'a'), (1.00, 'c')) t(x, y)", ref)

    def test_agent_sql_error(self):
        self.assertNoMatch("SELECT nope FROM nation", "SELECT n_name FROM nation", reason_contains="agent SQL failed")
        self.assertNoMatch(None, "SELECT 1", reason_contains="no SQL")

    def test_result_too_large(self):
        original = grader.MAX_GRADE_ROWS
        grader.MAX_GRADE_ROWS = 10
        try:
            self.assertNoMatch("SELECT n_name FROM nation", "SELECT n_name FROM nation LIMIT 1", reason_contains="too large")
        finally:
            grader.MAX_GRADE_ROWS = original

    def test_timeout(self):
        original = grader.GRADE_TIMEOUT_S
        grader.GRADE_TIMEOUT_S = 0.5
        try:
            self.assertNoMatch("SELECT COUNT(*) FROM lineitem a, lineitem b", "SELECT 1", reason_contains="timed out")
        finally:
            grader.GRADE_TIMEOUT_S = original


if __name__ == "__main__":
    unittest.main()
