"""Scaffold-paired bootstrap of rankings and transfer strata for the external assays."""

import csv
import math
from collections import defaultdict
from itertools import combinations

import numpy as np

from audit import OUT, write

METHODS = ["similarity", "transform_history", "predicted_delta"]


def read_output(name):
    with (OUT / name).open() as file:
        return list(csv.DictReader(file))


def ordering(rows, name):
    return sorted(
        range(len(rows)),
        key=lambda i: (
            float(rows[i]["rank_" + name]),
            -float(rows[i]["similarity"]),
            rows[i]["parent"],
            rows[i]["child"],
        ),
    )


def bootstrap(rows, methods=METHODS):
    names = sorted({r["scaffold"] for r in rows})
    ids = {s: i for i, s in enumerate(names)}
    scaffold = np.array([ids[r["scaffold"]] for r in rows])
    error = np.array([int(r["error_gt_1"]) for r in rows])
    ranks = {name: ordering(rows, name) for name in methods}
    rng = np.random.default_rng(20261209)
    boot = defaultdict(list)
    # Compute the finite-population score and reproduce target coverage after each resample.
    freq = np.ones(len(names), dtype=int)
    for draw in range(2001):
        w = freq[scaffold]
        n = int(w.sum())
        for fraction in [0.25, 0.5, 0.75, 1.0]:
            k = math.ceil(fraction * n)
            risk = {}
            for name, ind in ranks.items():
                weights = w[ind]
                prior = np.cumsum(weights) - weights
                kept = np.clip(k - prior, 0, weights)
                risk[name] = np.dot(kept, error[ind]) / k
            for a, b in combinations(methods, 2):
                boot[fraction, a, b].append(risk[b] - risk[a])
        if draw < 2000:
            freq = rng.multinomial(len(names), np.full(len(names), 1 / len(names)))
    for (fraction, a, b), values in boot.items():
        l, u = np.quantile(values[1:], [0.025, 0.975])
        yield dict(
            panel=rows[0]["panel"],
            coverage=fraction,
            reference=a,
            comparator=b,
            difference=values[0],
            bootstrap_025=l,
            bootstrap_975=u,
            scaffolds=len(names),
            draws=2000,
        )


def main():
    all_pairs = read_output("pairs.csv")
    dev_scaf = {r["scaffold"] for r in all_pairs if r["split"] == "dev"}
    panels = defaultdict(list)
    for r in read_output("ranking_cases.csv"):
        panels[r["panel"]].append(r)
    comparisons = []
    strata = []
    for name, rows in panels.items():
        if len({r["scaffold"] for r in rows}) >= 5:
            comparisons.extend(bootstrap(rows))
        for col, attr in [
            ("scaffold", lambda r: r["scaffold"] in dev_scaf),
            ("transform", lambda r: int(r["history_support"]) > 0),
        ]:
            for seen in [True, False]:
                sample = [r for r in rows if attr(r) == seen]
                events = sum(int(r["error_gt_1"]) for r in sample)
                strata.append(
                    dict(
                        panel=name,
                        stratum=col,
                        seen_in_development=int(seen),
                        accepted=len(sample),
                        errors=events,
                        risk=events / len(sample) if sample else "",
                        unique_molecules=len(
                            {r[side] for r in sample for side in ["parent", "child"]}
                        ),
                    )
                )
    write("paired_ranking_bootstrap.csv", comparisons)
    write("transfer_strata.csv", strata)


if __name__ == "__main__":
    main()
