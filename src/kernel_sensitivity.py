"""Exploratory direct-property kernel ridge and subsample-disagreement comparators."""

from collections import defaultdict
from math import ceil

import numpy as np
from rdkit import DataStructs

from audit import write
from chemistry import fingerprint
from uncertainty import read_output, ordering, bootstrap


def kernel(left, right):
    return np.array([DataStructs.BulkTanimotoSimilarity(fp, right) for fp in left], dtype=float)


def predict(K, X, y, indices):
    local = K[np.ix_(indices, indices)].copy()
    local.flat[:: len(indices) + 1] += 1.0
    yi = y[indices]
    mean = yi.mean()
    return mean + X[:, indices] @ np.linalg.solve(local, yi - mean)


def main():
    train = {}
    for r in read_output("pairs.csv"):
        if r["split"] == "dev":
            for end in ("parent", "child"):
                train[r[end]] = r[end + "_smiles"], float(r[end + "_logs"])
    train_ids = sorted(train)
    y = np.array([train[k][1] for k in train_ids])
    train_fps = [fingerprint(train[k][0]) for k in train_ids]
    rows = read_output("ranking_cases.csv")
    test = {r[side]: r[side + "_smiles"] for r in rows for side in ("parent", "child")}
    test_ids = sorted(test)
    assert set(test_ids).isdisjoint(train)
    index = {key: i for i, key in enumerate(test_ids)}
    K = kernel(train_fps, train_fps)
    X = kernel([fingerprint(test[k]) for k in test_ids], train_fps)
    predictions = predict(K, X, y, np.arange(len(y)))
    rng = np.random.default_rng(20261209)
    ensemble = np.array(
        [
            predict(K, X, y, np.sort(rng.choice(len(y), size=int(0.8 * len(y)), replace=False)))
            for _ in range(20)
        ]
    )
    panels = defaultdict(list)
    for r in rows:
        i, j = index[r["parent"]], index[r["child"]]
        r["rank_kernel_delta"] = float(abs(predictions[i] - predictions[j]))
        r["rank_kernel_disagreement"] = float(np.std(ensemble[:, i] - ensemble[:, j], ddof=1))
        panels[r["panel"]].append(r)
    result = []
    intervals = []
    for panel, rr in panels.items():
        methods = ["similarity", "kernel_delta", "kernel_disagreement"]
        for method in methods:
            ix = ordering(rr, method)
            for cvg in [0.25, 0.5, 0.75, 1.0]:
                n = ceil(cvg * len(ix))
                errors = sum(int(rr[i]["error_gt_1"]) for i in ix[:n])
                result.append(
                    dict(
                        panel=panel,
                        ranker=method,
                        target_coverage=cvg,
                        accepted_before=len(ix),
                        kept=n,
                        errors=errors,
                        risk=errors / n,
                        n_dev_molecules=len(train),
                    )
                )
        if len({r["scaffold"] for r in rr}) >= 5:
            intervals.extend(bootstrap(rr, methods))
    write("kernel_sensitivity.csv", result)
    write("kernel_ranking_cases.csv", rows)
    write("kernel_paired_bootstrap.csv", intervals)


if __name__ == "__main__":
    main()
