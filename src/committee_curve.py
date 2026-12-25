"""One-round query-by-committee with nested parent counts and a fixed audit fold."""
import argparse
import csv
import gzip

import numpy as np

from assay_triage import digest, read
from scaffold_curve import DEST, DRAWS, PANELS, SEED

SIZES = (50, 100, 200, "full")
QUEUES = ("local_history", "similarity", "shuffle", "diversity", "qbc")
MODES = ("measured", "copies", "weighted")
PREDICTIONS = "committee-predictions.csv.gz"
FOLDS = "committee-folds.csv"
SUMMARY = "committee-curve.csv"


def acquisition(train, x_parent, y_parent, x_child, fps, fold, full):
    """Fit on parents alone, then rank edits by between-tree prediction variance."""
    import weighted_downstream as w
    from sklearn.ensemble import ExtraTreesRegressor

    committee = ExtraTreesRegressor(n_estimators=20, bootstrap=True, max_features="sqrt",
                                    random_state=SEED + fold, n_jobs=1)
    committee.fit(x_parent, y_parent)
    variance = np.var([tree.predict(x_child) for tree in committee.estimators_], axis=0)
    shortlist, orders = w.rank_orders(train)
    order = sorted(range(len(train)), key=lambda i: (
        variance[i], train[i]["parent"], train[i]["child"]), reverse=True)
    if full:
        priorities = {}
    else:
        priorities = {k: orders[k] for k in QUEUES[:3]}
        priorities["diversity"] = w.diversity_order(train, shortlist, fps)
    priorities["qbc"] = np.asarray(order)
    kept = np.zeros(len(train), dtype=int)
    kept[shortlist[:len(train) * 6 // 10]] = 1
    for queue, copies, requested in w.route(np.ones(len(train), dtype=int), (shortlist, priorities), 10):
        assert np.array_equal(kept, copies + requested) and requested.sum() == len(train) // 10
        yield queue, copies.astype(bool), requested.astype(bool)


def train_panel(prop):
    import weighted_downstream as w
    from scipy.sparse import csr_matrix
    from sklearn.linear_model import Ridge

    rows, endpoints, field = w.panel(prop)
    ids = sorted(k for row in rows for k in (row["parent"], row["child"]))
    index = {k: i for i, k in enumerate(ids)}
    groups = np.array([endpoints[k]["scaffold"] for k in ids])
    assert len(index) == 2 * len(rows)
    assert all(groups[index[r[k]]] == r["scaffold"] for r in rows for k in ("parent", "child"))
    values = np.array([float(endpoints[k][field]) for k in ids])
    fps = {k: w.fingerprint(endpoints[k]["smiles"]) for k in ids}
    bits = [list(fps[k].GetOnBits()) for k in ids]
    offsets = np.cumsum([0] + [len(b) for b in bits])
    x = csr_matrix((np.ones(offsets[-1]), np.concatenate(bits), offsets), shape=(len(ids), 2048))
    fold = {s: int(digest("triage-downstream-v1", s), 16) % 5 for s in set(groups)}
    ranked = sorted(rows, key=lambda r: digest("committee-training-v1", r["parent"]))
    records = [dict(property=prop, identity=k, scaffold=groups[i], fold=fold[groups[i]],
                    observed=values[i]) for i, k in enumerate(ids)]
    audit = []
    for j in range(5):
        held = [i for i, s in enumerate(groups) if fold[s] == j]
        eligible = [r for r in ranked if fold[r["scaffold"]] != j]
        for size in SIZES:
            full = size == "full"
            train = [r for r in rows if fold[r["scaffold"]] != j] if full else eligible[:size]
            assert full or len(train) == size
            parents = np.array([index[r["parent"]] for r in train])
            children = np.array([index[r["child"]] for r in train])
            assert set(groups[parents]).isdisjoint(groups[held])
            orders = acquisition(train, x[parents], values[parents], x[children], fps, j, full)
            for queue, copies, requested in orders:
                real = np.r_[parents, children[requested]]
                alpha = w.tune(x[real], values[real], groups[real])
                # Label inheritance reads only the anchor measurement. All queues
                # use the same separately calibrated weights for their retained copies.
                training = np.r_[real, children[copies]]
                labels = np.r_[values[real], values[parents[copies]]]
                risk = np.array([float(r["local_history"]) for r in train])
                weights = np.r_[np.ones(len(real)), 1 - risk[copies]]
                assert np.all((weights > 0) & (weights <= 1))
                audit.append(dict(property=prop, sample=size, fold=j, queue=queue, held=len(held),
                                  anchors=len(parents), requests=requested.sum(), alpha=alpha,
                                  requested_ids=" ".join(r["child"] for r, yes in zip(train, requested) if yes)))
                for mode in (("measured",) if full else MODES):
                    n = len(real) if mode == "measured" else len(training)
                    weight = weights if mode == "weighted" else np.ones(n)
                    model = Ridge(alpha, solver="lsqr", tol=1e-6)
                    pred = model.fit(x[training[:n]], labels[:n], sample_weight=weight).predict(x[held])
                    for i, estimate in zip(held, pred):
                        records[i][f"{size}_{queue}_{mode}"] = estimate
        print(prop, "fold", j, "complete", flush=True)
    return audit, records


def refit():
    import weighted_downstream as w

    assert (w.SEED, w.DRAWS, w.QUEUES, w.MODES) == (SEED, DRAWS, QUEUES[:-1], MODES)
    folds, records = [], []
    for prop in PANELS:
        audit, predictions = train_panel(prop)
        folds.extend(audit)
        records.extend(predictions)
    w.write(FOLDS, folds)
    w.write(PREDICTIONS, records)


def read_predictions(filename):
    with gzip.open(DEST / filename, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(prop, records):
    """Pair every comparison by held molecule and resample its complete scaffold."""
    archived = {r["identity"]: r for r in read_predictions(prop + "-predictions.csv.gz")
                if r["sample"] == "full"}
    assert len(records) == len(archived) == len({r["identity"] for r in records})
    for record in records:
        old = archived[record["identity"]]
        assert all(old[k] == record[k] for k in ("scaffold", "fold", "observed"))
        for queue in QUEUES[:-1]:
            record[f"full_{queue}_measured"] = old[f"ridge_cv_{queue}_measured"]
    columns = [(size, queue, mode) for size in SIZES for queue in QUEUES
               for mode in (("measured",) if size == "full" else MODES)]
    errors = np.array([[abs(float(r[f"{s}_{q}_{m}"]) - float(r["observed"]))
                        for s, q, m in columns] for r in records])
    assert np.isfinite(errors).all()
    groups, label = np.unique([r["scaffold"] for r in records], return_inverse=True)
    counts = np.bincount(label)
    totals = np.column_stack([np.bincount(label, weights=e) for e in errors.T])
    means = errors.mean(axis=0)
    rng = np.random.default_rng(SEED)
    draws = np.empty((DRAWS, len(columns)))
    for start in range(0, DRAWS, 128):
        stop = min(start + 128, DRAWS)
        indices = rng.integers(len(groups), size=(stop - start, len(groups)))
        mass = np.array([np.bincount(ids, minlength=len(groups)) for ids in indices])
        draws[start:stop] = (mass @ totals) / (mass @ counts)[:, None]
    old_mae = {r["queue"]: float(r["mae"]) for r in read(DEST / "summary.csv")
               if r["property"] == prop and r["sample"] == "full"
               and r["model"] == "ridge_cv" and r["mode"] == "measured"}
    for j, (size, queue, mode) in enumerate(columns):
        if size == "full" and queue != "qbc":
            np.testing.assert_allclose(means[j], old_mae[queue], rtol=0, atol=1e-12)
        row = dict(property=prop, sample=size, model="ridge_cv", queue=queue, mode=mode,
                   n=len(records), scaffolds=len(groups), mae=means[j])
        for name, key in (("qbc", (size, "qbc", mode)),
                          ("local", (size, "local_history", mode)),
                          ("measured", (size, queue, "measured"))):
            k = columns.index(key)
            lo, hi = np.quantile(draws[:, j] - draws[:, k], (0.025, 0.975))
            row.update({"vs_" + name: means[j] - means[k], name + "_lo": lo, name + "_hi": hi})
        yield row


def curve():
    predictions = read_predictions(PREDICTIONS)
    folds = read(DEST / FOLDS)
    for prop in PANELS:
        records = [r for r in predictions if r["property"] == prop]
        arms = [r for r in folds if r["property"] == prop]
        assert len(arms) == 5 * (3 * len(QUEUES) + 1)
        for r in arms:
            n = int(r["anchors"])
            assert r["sample"] == "full" or n == int(r["sample"])
            assert int(r["requests"]) == n // 10 == len(set(r["requested_ids"].split()))
        yield from summarize(prop, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify estimates without refitting.")
    args = parser.parse_args()
    if not args.check:
        import weighted_downstream as w

        refit()
        w.write(SUMMARY, list(curve()))
        return
    saved = read(DEST / SUMMARY)
    for actual, row in zip(curve(), saved, strict=True):
        assert actual.keys() == row.keys()
        for key, value in actual.items():
            if isinstance(value, str):
                assert value == row[key]
            else:
                np.testing.assert_allclose(value, float(row[key]), rtol=0, atol=1e-12)
    print(f"Verified {len(saved)} tuned ridge rows against held predictions and the original full panel.")


if __name__ == "__main__":
    main()
