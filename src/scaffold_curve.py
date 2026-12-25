"""Extend weighted_downstream's local queue to nested 50% and 75% samples."""
import argparse
import csv
import gzip

import numpy as np

from assay_triage import OUT, digest, read

DEST = OUT / "weighted_downstream"
QUEUE = "local_history"
PANELS = ("KSOL", "LogD", "Sanford-Burnham")
PREDICTIONS = "scaffold-curve-predictions.csv.gz"
SUMMARY = "scaffold-curve.csv"
FOLDS = "scaffold-curve-folds.csv"
FRACTIONS = {"quarter": 25, "half": 50, "three_quarters": 75, "full": 100}
COMPARISONS = ("measured", "copies")
# Keep --check independent of RDKit, which expansion_budget imports transitively.
DRAWS = 10_000
SEED = 20261216


def train_panel(prop):
    import weighted_downstream as w
    from scipy.sparse import csr_matrix

    rows, endpoints, field = w.panel(prop)
    ids = sorted(k for row in rows for k in (row["parent"], row["child"]))
    index = {k: i for i, k in enumerate(ids)}
    groups = np.array([endpoints[k]["scaffold"] for k in ids])
    assert len(index) == 2 * len(rows)
    assert all(groups[index[r[k]]] == r["scaffold"] for r in rows for k in ("parent", "child"))
    values = np.array([float(endpoints[k][field]) for k in ids])
    bits = [list(w.fingerprint(endpoints[k]["smiles"]).GetOnBits()) for k in ids]
    offsets = np.cumsum([0] + [len(b) for b in bits])
    x = csr_matrix((np.ones(offsets[-1]), np.concatenate(bits), offsets), shape=(len(ids), 2048))
    fold = {s: int(digest("triage-downstream-v1", s), 16) % 5 for s in set(groups)}
    ranked = sorted(fold, key=lambda s: digest("weighted-training-v1", s))
    columns = [m + "_" + mode for m in w.MODELS for mode in w.MODES]
    audit, predictions = [], []
    for sample in ("half", "three_quarters"):
        estimates = np.full((len(ids), len(columns)), np.nan)
        for j in range(5):
            eligible = [s for s in ranked if fold[s] != j]
            active = set(eligible[:len(eligible) * FRACTIONS[sample] // 100])
            train = [r for r in rows if r["scaffold"] in active]
            held = [i for i, s in enumerate(groups) if fold[s] == j]
            shortlist, priorities = w.rank_orders(train)
            orders = shortlist, {QUEUE: priorities[QUEUE]}
            _, copies, measured = next(w.route(np.ones(len(train), dtype=int), orders, 10))
            anchors = [index[r["parent"]] for r in train]
            requests = [index[r["child"]] for r, yes in zip(train, measured) if yes]
            inherited = [r for r, yes in zip(train, copies) if yes]
            real = anchors + requests
            training = real + [index[r["child"]] for r in inherited]
            assert len(requests) == len(train) // 10
            assert len(training) == len(set(training)) == len(train) + len(train) * 6 // 10
            assert set(groups[training]) == active and active.isdisjoint(groups[held])
            labels = np.r_[values[real], [values[index[r["parent"]]] for r in inherited]]
            weights = np.r_[np.ones(len(real)), [1 - float(r["local_history"]) for r in inherited]]
            assert np.all((weights > 0) & (weights <= 1))
            alpha = w.tune(x[real], values[real], groups[real])
            audit.append(dict(property=prop, sample=sample, fold=j, queue=QUEUE,
                              train_scaffolds=len(active), anchors=len(anchors),
                              requests=len(requests), copies=len(inherited), held=len(held),
                              alpha=alpha, mean_copy_weight=weights[len(real):].mean()))
            runs = []
            for mode in w.MODES:
                n = len(real) if mode == "measured" else len(training)
                weight = weights if mode == "weighted" else np.ones(n)
                runs.append(w.predict(x[training[:n]], labels[:n], weight, x[held], alpha))
            estimates[held] = np.asarray(runs).T.reshape(len(held), -1)
            print(prop, sample, j, len(active), "scaffolds", flush=True)
        assert np.isfinite(estimates).all()
        for i, k in enumerate(ids):
            predictions.append(dict(property=prop, sample=sample, identity=k, fold=fold[groups[i]],
                                    scaffold=groups[i], observed=values[i],
                                    **dict(zip(columns, estimates[i]))))
    return audit, predictions


def refit():
    import weighted_downstream as w

    assert (DRAWS, SEED) == (w.DRAWS, w.SEED)
    folds, predictions = [], []
    for prop in PANELS:
        audit, records = train_panel(prop)
        folds.extend(audit)
        predictions.extend(records)
    w.write(FOLDS, folds)
    w.write(PREDICTIONS, predictions)


def summarize(prop, sample, records):
    """Resample held scaffolds in lockstep for every model and label policy."""
    columns = [(model, mode) for model in ("ridge_cv", "lightgbm")
               for mode in ("measured", "copies", "weighted")]
    groups, label = np.unique([r["scaffold"] for r in records], return_inverse=True)
    errors = np.array([[abs(float(r[f"{model}_{mode}"]) - float(r["observed"]))
                        for model, mode in columns] for r in records])
    assert np.isfinite(errors).all()
    counts = np.bincount(label)
    totals = np.column_stack([np.bincount(label, weights=e) for e in errors.T])
    means = errors.mean(axis=0)
    rng = np.random.default_rng(SEED)
    draws = np.empty((DRAWS, len(columns)))
    for i in range(DRAWS):
        mass = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
        draws[i] = (mass @ totals) / (mass @ counts)
    for j, (model, mode) in enumerate(columns):
        row = dict(property=prop, sample=sample, model=model, queue=QUEUE, mode=mode,
                   n=len(records), scaffolds=len(groups), mae=means[j])
        for other in COMPARISONS:
            k = columns.index((model, other))
            lo, hi = np.quantile(draws[:, j] - draws[:, k], (0.025, 0.975))
            row.update({"vs_" + other: means[j] - means[k],
                        other + "_lo": lo, other + "_hi": hi})
        yield row


def curve():
    original = [r for r in read(DEST / "summary.csv") if r["queue"] == QUEUE]
    with gzip.open(DEST / PREDICTIONS, "rt", newline="") as stream:
        new = list(csv.DictReader(stream))
    results = []
    for prop in PANELS:
        for sample, percent in FRACTIONS.items():
            if percent in (25, 100):
                selected = [r for r in original if r["property"] == prop and r["sample"] == sample]
            else:
                records = [r for r in new if r["property"] == prop and r["sample"] == sample]
                assert len({r["identity"] for r in records}) == len(records)
                selected = list(summarize(prop, sample, records))
            assert len(selected) == 6
            for row in selected:
                row = {key: value for key, value in row.items()
                       if not any(x in key for x in ("similarity", "shuffle", "diversity"))}
                results.append(dict(percent=percent, **row))
        assert len({(int(r["n"]), int(r["scaffolds"])) for r in results if r["property"] == prop}) == 1
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Replay archived predictions without fitting.")
    args = parser.parse_args()
    if not args.check:
        import weighted_downstream as w

        refit()
        w.write(SUMMARY, curve())
        return
    expected = read(DEST / SUMMARY)
    for actual, saved in zip(curve(), expected, strict=True):
        assert actual.keys() == saved.keys()
        for key, value in actual.items():
            if isinstance(value, str):
                assert value == saved[key]
            else:
                np.testing.assert_allclose(value, float(saved[key]), atol=1e-12, rtol=1e-12)
    print(f"Verified {len(expected)} rows: four training fractions, three panels, two models, three modes.")


if __name__ == "__main__":
    main()
