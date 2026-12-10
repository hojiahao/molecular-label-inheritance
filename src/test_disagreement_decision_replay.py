"""Exhaustive small-panel tests for the masked decision experiment."""
import unittest
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import comb

from disagreement_decision_replay import replay, sampling_outcomes


def enumerated_interval(population, sample, observed):
    samples = list(combinations(range(population), sample))
    compatible = []
    for errors in range(population + 1):
        values = [sum(i < errors for i in draw) for draw in samples]
        if (80 * sum(x >= observed for x in values) >= len(samples)
                and 80 * sum(x <= observed for x in values) >= len(samples)):
            compatible.append(errors)
    return min(compatible), max(compatible)


class DecisionReplayTests(unittest.TestCase):
    def test_all_interval_endpoints(self):
        # The independent enumeration includes censoring all/none and a census.
        for n in range(1, 6):
            for sample in range(1, n + 1):
                for errors in range(n + 1):
                    for observed, lo, hi, _ in sampling_outcomes(n, errors, sample):
                        self.assertEqual((lo, hi), enumerated_interval(n, sample, observed))

    def test_full_difference_includes_known_errors(self):
        # Enumerate pairs of actual samples from labelled finite populations.
        h_labels, s_labels = [1, 0, 0, 0], [1, 1, 0, 0, 0]
        budget, known = 3, -1
        expected = Counter()
        for hist, sim in product(combinations(h_labels, budget), combinations(s_labels, budget)):
            lh, uh = enumerated_interval(len(h_labels), budget, sum(hist))
            ls, us = enumerated_interval(len(s_labels), budget, sum(sim))
            if known + uh - ls < 0:
                expected["use_history"] += 1
            elif known + lh - us > 0:
                expected["use_similarity"] += 1
            else:
                expected["retain_current_policy"] += 1
        result = replay(known, (4, 1), (5, 2), budget)
        for action in ("use_history", "use_similarity", "retain_current_policy"):
            self.assertEqual(result[action], Fraction(expected[action], comb(4, 3)*comb(5, 3)))

    def test_full_census_and_tie(self):
        for known, action in [(-1, "use_history"), (0, "retain_current_policy"), (1, "use_similarity")]:
            self.assertEqual(replay(known, (4, 2), (3, 2), 5)[action], 1)


if __name__ == "__main__":
    unittest.main()
