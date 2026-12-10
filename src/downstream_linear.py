"""Replay the frozen downstream selections with a ridge regressor on fingerprint bits."""
import csv
from pathlib import Path

import numpy as np

from chemistry import fingerprint
from downstream_solubility import OUT, RULES, assign, read

DEST = OUT / "downstream_linear"


def save(name, rows):
    with (DEST / name).open("w", newline="") as stream:
        table = csv.DictWriter(stream, rows[0])
        table.writeheader()
        table.writerows(rows)


def main():
    DEST.mkdir(exist_ok=True)
    records = sorted(read(OUT / "downstream_solubility/predictions.csv"),
                     key=lambda row: row["identity"])
    lookup = {r["identity"]: i for i, r in enumerate(records)}
    x = np.zeros((len(records), 2048), dtype=np.uint8)
    seen = set()
    for row in read(OUT / "source_extension/endpoints.csv"):
        identity = row["identity"]
        if identity in lookup:
            assert identity not in seen
            x[lookup[identity], list(fingerprint(row["smiles"]).GetOnBits())] = 1
            seen.add(identity)
    assert len(seen) == len(records) == len(lookup)
    folds = np.array([int(r["fold"]) for r in records])
    anchors = np.array([assign("role", r["identity"]) % 2 == 0 for r in records])
    y = np.array([float(r["observed"]) for r in records])
    selections = list(read(OUT / "downstream_solubility/selections.csv"))
    expected = list(read(OUT / "downstream_solubility/folds.csv"))
    predictions = np.full((len(records), len(RULES)), np.nan)
    for fold in range(5):
        base = np.flatnonzero((folds != fold) & anchors)
        test = np.flatnonzero(folds == fold)
        for group in ("anchors", "similarity", "history", "hash"):
            rules = [r for r in RULES if r.split("_")[0] == group]
            rows = [r for r in selections if group != "anchors"
                    and int(r["fold"]) == fold and int(r[group])]
            children = [lookup[r["child"]] for r in rows]
            donors = [lookup[r["anchor"]] for r in rows]
            assert all(anchors[i] and folds[i] != fold for i in donors)
            train = np.array([*base, *children])
            assert len(set(train)) == len(train) and all(folds[train] != fold)
            spec = next(r for r in expected if int(r["fold"]) == fold and r["rule"] == rules[0])
            assert (len(base), len(children), len(test)) == tuple(int(spec[k]) for k in
                       ("measured_anchors", "added", "test_molecules"))
            features = x[train].astype(np.float64)
            x_mean = features.mean(axis=0)
            features -= x_mean
            labels = np.column_stack([np.concatenate((y[base], y[donors] if rule.endswith("_copy")
                                                       else y[children])) for rule in rules])
            y_mean = labels.mean(axis=0)
            gram = features.T @ features
            gram.flat[::gram.shape[0] + 1] += 1.
            weights = np.linalg.solve(gram, features.T @ (labels - y_mean))
            predictions[np.ix_(test, [RULES.index(r) for r in rules])] = (x[test] - x_mean) @ weights + y_mean
    assert np.isfinite(predictions).all()
    save("predictions.csv", [dict(identity=row["identity"], scaffold=row["scaffold"],
                                   fold=row["fold"], observed=y[i], **dict(zip(RULES, predictions[i])))
                              for i, row in enumerate(records)])
    errors = abs(predictions - y[:, None])
    _, group = np.unique([r["scaffold"] for r in records], return_inverse=True)
    counts = np.bincount(group)
    totals = np.array([np.bincount(group, weights=e) for e in errors.T]).T
    rng = np.random.default_rng(41091)
    draws = []
    for _ in range(2000):
        index = rng.integers(len(counts), size=len(counts))
        draws.append(totals[index].sum(axis=0) / counts[index].sum())
    draws = np.asarray(draws)
    mae = errors.mean(axis=0)
    lo, hi = np.quantile(draws - draws[:, [0]], (.025, .975), axis=0)
    save("summary.csv", [dict(rule=r, molecules=len(records), scaffolds=len(counts), mae=mae[j],
                              delta_from_anchors=mae[j]-mae[0], ci_low=lo[j], ci_high=hi[j])
                         for j, r in enumerate(RULES)])


if __name__ == "__main__":
    main()
