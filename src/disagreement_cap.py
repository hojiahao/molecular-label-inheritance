"""Exact bounded-limit sensitivity for two fixed label-copy rules."""
import csv
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DEST = OUT / "disagreement_cap"


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def interval(bound, qualifier, factor):
    if qualifier == ">":
        return bound, bound * factor, True, False
    if qualifier == "<":
        return bound / factor, bound, False, True
    assert qualifier == "="
    return bound, bound, False, False


def strict_dominance(lower, upper, lower_open, upper_open):
    return lower > 10 * upper or (lower == 10 * upper and (lower_open or upper_open))


def error_bounds(x, y):
    certain = strict_dominance(x[0], y[1], x[2], y[3]) or strict_dominance(y[0], x[1], y[2], x[3])
    possible = x[1] > 10 * y[0] or y[1] > 10 * x[0]
    return int(certain), int(possible)


def candidate_values(value, qualifier, cap):
    if qualifier == "=":
        return [value]
    offsets = [Fraction(1, 10000), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1)]
    factors = [1 + (cap - 1) * t for t in offsets]
    return [value * f if qualifier == ">" else value / f for f in factors]


def fit_assignment(values, pairs, sign):
    # The search is only used to exhibit feasible assignments. Bounds use all real values.
    states = {key: 0 for key in values}
    neighbors = defaultdict(list)
    for a,b,d in pairs:
        errors = [[int(x > 10*y or y > 10*x) for y in values[b]] for x in values[a]]
        neighbors[a].append((b, d, errors))
        neighbors[b].append((a, d, list(zip(*errors))))
    movable = sorted(key for key in values if len(values[key]) > 1)
    changed = True
    while changed:
        changed = False
        for key in movable:
            scores = [sign * sum(d * e[k][states[b]] for b, d, e in neighbors[key]) for k in range(len(values[key]))]
            best = max(range(len(scores)), key=scores.__getitem__)
            if scores[best] > scores[states[key]]:
                states[key] = best
                changed = True
    counts = {1: 0, -1: 0}
    for a,b,d in pairs:
        x, y = values[a][states[a]], values[b][states[b]]
        counts[d] += int(x > 10*y or y > 10*x)
    return counts[1] - counts[-1], states


def main():
    records = rows(OUT / "source_ranking/censored_selection.csv")
    pairs = [(r["parent"], r["child"], int(r["transform_history"]) - int(r["similarity"]))
             for r in records if r["transform_history"] != r["similarity"]]
    ids = {k for a,b,_ in pairs for k in (a,b)}
    endpoints = {r["identity"]: (Fraction(r["value_ug_ml"]) / Fraction(r["mw_g_mol"]), r["qualifier"])
                 for r in rows(OUT / "source_extension/endpoints.csv") if r["identity"] in ids}
    assert set(endpoints) == ids and len(pairs) == 6352
    DEST.mkdir(exist_ok=True)
    summary, witness = [], []
    for value in ["1.01","1.10","1.25","1.50","2","3","5","10"]:
        cap = Fraction(value)
        intervals = {k: interval(v,q,cap) for k,(v,q) in endpoints.items()}
        lo, hi = 0,0
        for a,b,d in pairs:
            low, high = error_bounds(intervals[a],intervals[b])
            lo += low if d == 1 else -high
            hi += high if d == 1 else -low
        grid = {k: candidate_values(v,q,cap) for k,(v,q) in endpoints.items()}
        low_score, low_state = fit_assignment(grid, pairs, -1)
        high_score, high_state = fit_assignment(grid, pairs, 1)
        assert lo <= low_score <= high_score <= hi
        for k in sorted(ids):
            if len(grid[k]) > 1:
                witness.append(dict(cap=value, identity=k, low_assignment_index=low_state[k], high_assignment_index=high_state[k]))
        summary.append(dict(cap=value,outer_lower=lo,feasible_low=low_score,feasible_high=high_score,
                            outer_upper=hi,kept_per_rule=7708))
    save(DEST/"sensitivity.csv",summary)
    save(DEST/"witness_indices.csv",witness)
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
