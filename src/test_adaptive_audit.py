"""Regression tests for pre-audit allocation and predictive integration."""
import unittest
from math import comb, prod

from adaptive_audit import _forecast, candidate_designs, choose_design
from finite_batch_audit import remaining_upper
from partial_release import exact_yield, release_size


class AdaptiveAuditTests(unittest.TestCase):
    def test_forecast_matches_full_predictive_sum(self):
        # Rising factorials give independent weights. Include all zero releases.
        def rising(start, length):
            return prod(start + j for j in range(length))

        for a, b in ((0.5, 0.5), (1.5, 12.5), (9.1, 0.9)):
            for m in (0, 1, 4, 17, 31):
                for q in (0, 20, 50, 90):
                    total = 0
                    for x in range(m + 1):
                        mass = comb(m, x) * rising(a, x) * rising(b, m - x) / rising(a + b, m)
                        bound = remaining_upper(20 + m, m, x)
                        total += mass * release_size(20, 11, bound, q)
                    self.assertAlmostEqual(_forecast(20, 11, m, q, a, b), total, places=10)

    def test_foldwise_prefix_and_scaffold_discount(self):
        folds = [
            [("a", 0), ("a", 0), ("b", 1), ("b", 1)],
            [("c", 0), ("d", 1), ("d", 1), ("e", 1)],
        ]
        designs = candidate_designs(folds, 50, 10)
        self.assertEqual(len(designs), 12)
        half, = [r for r in designs if r["core_pct"] == r["audit_pct"] == 50]
        self.assertEqual((half["history_pairs"], half["history_errors"]), (4, 1))
        self.assertAlmostEqual(half["effective_pairs"], 16 / 6)
        self.assertAlmostEqual(half["predicted_risk"], (0.5 + 4 / 6) / (1 + 16 / 6))

    def test_selection_responds_to_historical_risk(self):
        clean = [[(k, 0) for k in range(100)]]
        risky_tail = [[(k, int(k >= 50)) for k in range(100)]]
        self.assertEqual(choose_design(clean, 440, 88)["core_pct"], 100)
        chosen = choose_design(risky_tail, 440, 88)
        self.assertEqual((chosen["core_pct"], chosen["audit_pct"]), (50, 50))
        self.assertEqual(chosen["audits"] + chosen["targeted"], 88)

    def test_impossible_release_has_deterministic_tie_break(self):
        chosen = choose_design([[("a", 0)]], 10, 4, 0)
        self.assertEqual(chosen["predicted_copies"], 0)
        self.assertEqual((chosen["core_pct"], chosen["audit_pct"]), (50, 25))

    def test_joint_guarantee_survives_a_wrong_forecast(self):
        # Plan once from an error-free history. Score all possible pool error
        # counts in the new batch and allow even the entire fringe to be wrong.
        chosen = choose_design([[(i, 0) for i in range(40)]], 50, 20)
        core, audits = chosen["core"], chosen["audits"]
        chances = []
        for errors in range(core + audits + 1):
            result = exact_yield(core, audits, errors, [1] * (50 - core), 20)
            chances.append(result["unsafe_release_probability"])
        self.assertGreater(max(chances), 0)
        self.assertLessEqual(max(chances), 0.05)

    def test_reject_bad_history(self):
        for history in ([], [[]], [[("a", 2)]], [[("a", 0)], [("a", 1)]]):
            with self.assertRaises(ValueError):
                choose_design(history, 50, 10)


if __name__ == "__main__":
    unittest.main()
