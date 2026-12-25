"""Check the nested audit independently by counting samples without replacement."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import comb
import unittest

from finite_batch_audit import remaining_upper
from nested_release import cutoff, decide, replay


ALPHA = Fraction(1, 20)


@lru_cache(maxsize=None)
def upper_by_enumeration(n, m, observed, alpha):
    """Invert all possible error counts, retaining equality at the tail."""
    total = comb(n, m)
    for errors in range(n - m + observed, observed - 1, -1):
        ways = sum(comb(errors, k) * comb(n - errors, m - k)
                   for k in range(observed + 1))
        if ways * alpha.denominator >= total * alpha.numerator:
            return errors - observed
    raise AssertionError("The observed error count must be compatible")


def sample_counts(n, errors, m):
    for observed in range(max(0, m - n + errors), min(m, errors) + 1):
        yield observed, comb(errors, observed) * comb(n - errors, m - observed)


class NestedReleaseTests(unittest.TestCase):
    def test_inversion_agrees_with_whole_batch_and_subpool(self):
        for n in range(2, 17):
            inner = n // 2
            for m in range(n):
                bounds = [remaining_upper(n, m, k) for k in range(m + 1)]
                self.assertEqual(bounds, [upper_by_enumeration(n, m, k, ALPHA)
                                          for k in range(m + 1)])
                for q in (10, 20, 30, 50):
                    h, worst = cutoff(n, m, q, ALPHA)
                    self.assertIsInstance(worst, Fraction)
                    self.assertLess(worst, ALPHA)
                    permitted = [k for k, upper in enumerate(bounds)
                                 if 100 * upper <= q * (n - m)]
                    self.assertEqual(permitted, list(range(h + 1)))
                    for j in range(max(0, m - (n - inner)), min(m, inner) + 1):
                        for x in range(j + 1):
                            bound = upper_by_enumeration(inner, j, x, ALPHA - worst)
                            rescue = inner - j if 100 * bound <= q * (inner - j) else 0
                            for y in range(m - j + 1):
                                expected = n - m if x + y in permitted else rescue
                                self.assertEqual(decide(n, m, q, j, x, y), expected,
                                                 (n, m, q, j, x, y))

    def test_joint_risk_for_every_inner_and_outer_error_count(self):
        # Within each part all configurations of the same size are equivalent.
        # Enumerating their counts covers every assignment of the binary labels.
        issued_count = lru_cache(maxsize=None)(decide)
        for n in range(2, 17):
            inner = n // 2
            outer = n - inner
            for m in range(n):
                total = comb(n, m)
                for q in (10, 20, 30, 50):
                    full_max = 0
                    for inside in range(inner + 1):
                        for outside in range(outer + 1):
                            mass = full_errors = rescue_errors = 0
                            for j in range(max(0, m - outer), min(m, inner) + 1):
                                for x, left in sample_counts(inner, inside, j):
                                    for y, right in sample_counts(outer, outside, m - j):
                                        weight = left * right
                                        mass += weight
                                        issued = issued_count(n, m, q, j, x, y)
                                        if 100 * remaining_upper(n, m, x + y) <= q * (n - m):
                                            self.assertEqual(issued, n - m)
                                            if 100 * (inside + outside - x - y) > q * issued:
                                                full_errors += weight
                                        elif issued and 100 * (inside - x) > q * issued:
                                            rescue_errors += weight
                            self.assertEqual(mass, total)
                            self.assertLessEqual(20 * (full_errors + rescue_errors), total,
                                                 (n, m, q, inside, outside))
                            full_max = max(full_max, full_errors)
                    self.assertEqual(cutoff(n, m, q, ALPHA)[1], Fraction(full_max, total))

    def test_discrete_tail_equality_is_retained(self):
        # For one actual error, observing zero has probability exactly 1/20.
        self.assertEqual(cutoff(20, 19, 20, ALPHA), (-1, Fraction(0)))

    def test_rescue_at_twenty_percent(self):
        # A single detected error prevents full release. Its location matters.
        self.assertEqual(cutoff(49, 24, 20, ALPHA), (0, Fraction(25, 1974)))
        self.assertEqual(decide(49, 24, 20, 19, 0, 0), 25)
        self.assertEqual(decide(49, 24, 20, 19, 0, 1), 5)
        self.assertEqual(decide(49, 24, 20, 19, 1, 0), 0)
        self.assertEqual(decide(114, 19, 20, 17, 0, 1), 40)

    def test_second_attempt_cannot_spend_the_full_alpha_again(self):
        # This subpool would pass at 5% (tail 1/21). After accounting for
        # whole-batch errors its tail is larger than the remaining allowance.
        self.assertEqual(remaining_upper(21, 16, 0), 1)
        self.assertEqual(decide(42, 17, 20, 16, 0, 1), 0)

    def test_replay_matches_individual_draws_including_zero_gain(self):
        # Include a safe full release, no available rescue, a useful rescue,
        # and occasional unsafe rescues. No stratum weights are used here.
        n, m, q = 16, 8, 50
        half = n // 2
        for inside, outside in ((0, 0), (3, 4), (0, 8), (2, 2)):
            bad = set(range(inside)) | set(range(half, half + outside))
            counts = Counter()
            for draw in combinations(range(n), m):
                unseen = set(range(n)).difference(draw)
                observed = len(bad.intersection(draw))
                kept = {i for i in unseen if i < half}
                j = half - len(kept)
                x = inside - len(bad.intersection(kept))
                issued = decide(n, m, q, j, x, observed - x)
                if 100 * remaining_upper(n, m, observed) <= q * len(unseen):
                    counts["expected_whole"] += issued
                elif issued:
                    unseen = kept
                    counts["expected_extra"] += issued
                    counts["expected_correct_extra"] += len(kept - bad)
                    counts["fallback_probability"] += 1
                    counts["unsafe_fallback_probability"] += 100 * len(kept & bad) > q * issued
                counts["expected_nested"] += issued
                if issued and 100 * len(unseen & bad) > q * issued:
                    counts["unsafe_release_probability"] += 1
                else:
                    counts["expected_copies_in_compliant_releases"] += issued

                # Reference design splits alpha equally between both attempts.
                split_pool = set(range(n)).difference(draw)
                if 100 * upper_by_enumeration(n, m, observed, ALPHA / 2) > q * len(split_pool):
                    split_pool = kept
                    if 100 * upper_by_enumeration(half, j, x, ALPHA / 2) > q * len(kept):
                        split_pool = set()
                counts["expected_equal_split"] += len(split_pool)
                counts["unsafe_equal_split_probability"] += 100 * len(split_pool & bad) > q * len(split_pool)
            result = replay(n, m, q, inside, outside)
            for key, value in result.items():
                if key not in ("full_cutoff", "worst_full", "fallback_alpha"):
                    self.assertEqual(value, counts[key] / comb(n, m), (inside, outside, key))
            if (inside, outside) in ((0, 0), (3, 4)):
                self.assertEqual(result["expected_extra"], 0)
            else:
                self.assertGreater(result["expected_extra"], 0)


if __name__ == "__main__":
    unittest.main()
