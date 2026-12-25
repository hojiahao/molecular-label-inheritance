"""Retrospective replay of whole-pool release with a ranked fallback.

All decisions use the checks from a single simple random sample. Neither the
unknown error counts nor the subsequent comparison of designs enters decide().
"""
import argparse
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from math import comb

from assay_triage import OUT, read
from release_transfer import DEST, cohorts, key, save, shortlist

ALPHA = Fraction(1, 20)


def sample_counts(population, errors, draws):
    """Number of unordered samples having each possible error count."""
    start = max(0, draws - (population - errors))
    for observed in range(start, min(draws, errors) + 1):
        yield observed, comb(errors, observed) * comb(population - errors, draws - observed)


@lru_cache(maxsize=None)
def cutoff(n, m, ceiling_pct, alpha):
    """Largest passing count and exact worst-case probability of an unsafe release."""
    if not 0 <= m <= n or not 0 <= ceiling_pct < 100 or not 0 < alpha < 1:
        raise ValueError("Invalid population, sample size, ceiling or tail probability")
    if n == m:
        return -1, Fraction(0)
    allowed = ceiling_pct * (n - m) // 100
    total = comb(n, m)

    def tail(observed):
        # At this total, one more unaudited error than allowed is present.
        errors = allowed + 1 + observed
        mass = sum(ways for count, ways in sample_counts(n, errors, m) if count <= observed)
        return Fraction(mass, total)

    # Adding a population error increases the observed count by at most one.
    # Thus tail(x) is nondecreasing. Retain equality in the confidence set.
    low, high = -1, m
    while high - low > 1:
        middle = (low + high) // 2
        if tail(middle) < alpha:
            low = middle
        else:
            high = middle
    return low, tail(low) if low >= 0 else Fraction(0)


def decide(n, m, ceiling_pct, j, x, y):
    """Use j checks in the low-risk half, with x errors inside and y outside."""
    inner = n // 2
    if not (0 <= x <= j <= inner and 0 <= y <= m - j <= n - inner):
        raise ValueError("Impossible split of the audit")
    h, spent = cutoff(n, m, ceiling_pct, ALPHA)
    if x + y <= h:
        return n - m
    inner_h, _ = cutoff(inner, j, ceiling_pct, ALPHA - spent)
    return inner - j if x <= inner_h else 0


def replay(n, m, ceiling_pct, inside, outside):
    """Sum integer multiplicities over locations and outcomes of the same audit."""
    inner = n // 2
    if not (0 <= inside <= inner and 0 <= outside <= n - inner):
        raise ValueError("Error count exceeds its stratum")
    h, spent = cutoff(n, m, ceiling_pct, ALPHA)
    split_h, _ = cutoff(n, m, ceiling_pct, ALPHA / 2)
    total = comb(n, m)
    mass = whole = extra = extra_correct = fallback = 0
    unsafe = extra_unsafe = compliant = split = split_unsafe = 0
    for j in range(max(0, m - (n - inner)), min(m, inner) + 1):
        inner_h, _ = cutoff(inner, j, ceiling_pct, ALPHA - spent)
        split_inner_h, _ = cutoff(inner, j, ceiling_pct, ALPHA / 2)
        right = list(sample_counts(n - inner, outside, m - j))
        for x, left_weight in sample_counts(inner, inside, j):
            for y, right_weight in right:
                ways = left_weight * right_weight
                mass += ways
                all_errors = inside + outside - x - y
                if x + y <= split_h:
                    split += ways * (n - m)
                    split_unsafe += ways * (100 * all_errors > ceiling_pct * (n - m))
                elif x <= split_inner_h:
                    split += ways * (inner - j)
                    split_unsafe += ways * (100 * (inside - x) > ceiling_pct * (inner - j))
                if x + y <= h:
                    issued = n - m
                    errors = all_errors
                    whole += ways * issued
                elif x <= inner_h:
                    issued = inner - j
                    errors = inside - x
                    extra += ways * issued
                    extra_correct += ways * (issued - errors)
                    fallback += ways
                    extra_unsafe += ways * (100 * errors > ceiling_pct * issued)
                else:
                    continue
                if 100 * errors > ceiling_pct * issued:
                    unsafe += ways
                else:
                    compliant += ways * issued
    if mass != total or Fraction(max(unsafe, split_unsafe), total) > ALPHA:
        raise ArithmeticError("Invalid sample mass or unsafe-release probability")
    if Fraction(extra_unsafe, total) > ALPHA - spent or Fraction(unsafe - extra_unsafe, total) > spent:
        raise ArithmeticError("Risk allocation exceeded")
    return dict(full_cutoff=h, worst_full=float(spent), fallback_alpha=float(ALPHA - spent),
                expected_whole=whole / total, expected_equal_split=split / total,
                expected_nested=(whole + extra) / total, expected_extra=extra / total,
                expected_correct_extra=extra_correct / total, fallback_probability=fallback / total,
                expected_copies_in_compliant_releases=compliant / total,
                unsafe_release_probability=unsafe / total,
                unsafe_fallback_probability=extra_unsafe / total,
                unsafe_equal_split_probability=split_unsafe / total)


def batches():
    scores = OUT / "calibrated_pairs"
    choices = {r["endpoint"]: r["selected"] for r in read(scores / "calibration_queue.csv")}
    panels = defaultdict(list)
    for row in read(scores / "heldout.csv"):
        panels[row["endpoint"]].append(row)
    for panel, group in sorted(panels.items()):
        # Earlier panels store negative similarity as a risk score.
        kept = sorted(group, key=lambda r: (float(r["similarity"]), key(r)))[:len(group)*6//10]
        ranked = sorted(kept, key=lambda r: (float(r[choices[panel]]), key(r)))
        yield panel, len(group), [int(r["error"]) for r in ranked]

    truth = {key(r): int(r["error"]) for r in cohorts() if r["batch"] != "calibration"}
    groups = defaultdict(list)
    for row in read(DEST / "rankings.csv"):
        if row["batch"] != "calibration":
            groups[row["batch"]].append(row)
    for batch, group in sorted(groups.items()):
        yield batch, len(group), [truth[key(r)] for r in shortlist(group)]


def experiment():
    previous = read(OUT / "finite_batch_audit/partial_release.csv")
    references = {(r["endpoint"], int(r["audit_pct"]), int(r["ceiling_pct"])): r
                  for r in previous if r["arm"] == "calibration_choice" and r["core_pct"] == "100"}
    references.update({(r["batch"], int(r["audit_pct"]), int(r["ceiling_pct"])): r
                       for r in read(DEST / "yields.csv") if r["core_pct"] == "100"})
    for batch, count, errors in batches():
        budget = count // 10
        for fraction in (50, 100):
            m = budget * fraction // 100
            n = len(errors) - budget + m
            inside = sum(errors[:n//2])
            outside = sum(errors[n//2:n])
            for ceiling in (10, 20, 30):
                result = replay(n, m, ceiling, inside, outside)
                reference = references[batch, fraction, ceiling]
                if abs(result["expected_whole"] - float(reference["expected_copies"])) > 1e-8:
                    raise ValueError("Whole-pool release differs from the archived comparison")
                yield dict(batch=batch, pairs=count, budget=budget, audit_pct=fraction,
                           population=n, audits=m, ceiling_pct=ceiling, low_errors=inside,
                           high_errors=outside, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    rows = list(experiment())
    save("nested.csv", rows, parser.parse_args().check)
    print(len(rows), "matched designs. Maximum joint violation:",
          max(r["unsafe_release_probability"] for r in rows))
    for row in rows:
        if row["ceiling_pct"] == 20:
            print(row["batch"], row["audit_pct"], *(round(row[k], 4) for k in
                  ("expected_whole", "expected_equal_split", "expected_nested",
                   "expected_extra", "expected_correct_extra", "unsafe_release_probability")))
