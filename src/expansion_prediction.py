"""Five-fold downstream comparison for fixed readout budgets on ExpansionRx."""
import numpy as np

from assay_triage import digest, read
from chemistry import fingerprint
from expansion_budget import DRAWS, METHODS, SEED, rank_orders, route, test_rows
from expansion_panel import DEST, PROPERTIES, write

REGRESSORS = ("5nn", "ridge")
STRATEGIES = ["anchors"] + [method + suffix for method in METHODS for suffix in ("", "_measured")]


def prediction(train, test, features, labels):
    # Sort IDs before calling to preserve the original tie break.
    x = features[train]
    held = features[test]
    joint = held @ x.T
    union = held.sum(axis=1)[:, None] + x.sum(axis=1)[None, :] - joint
    top = np.argsort(-joint / union, axis=1, kind="stable")[:, :5]
    neighbor = labels[top].mean(axis=1)

    # The dual solve is smaller than fitting all 2,048 centered feature columns.
    average = x.mean(axis=0)
    centered = x - average
    gram = centered @ centered.T
    gram.flat[::len(gram) + 1] += 1.0
    weights = np.linalg.solve(gram, labels - labels.mean())
    ridge = ((held - average) @ centered.T) @ weights + labels.mean()
    return np.stack((neighbor, ridge), axis=1)


def training_sets(prop, fold, train, values, actions):
    anchors = {r["parent"]: values[r["parent"]] for r in train}
    yield "anchors", anchors
    for method, copies, measured in route(np.ones(len(train), dtype=int), rank_orders(train), 10):
        measured_only = anchors.copy()
        inherited = {}
        for r, c, m in zip(train, copies, measured):
            if m:
                measured_only[r["child"]] = values[r["child"]]
            if c:
                inherited[r["child"]] = values[r["parent"]]
            actions.append(dict(property=prop, fold=fold, method=method, parent=r["parent"],
                                child=r["child"], action="copy" if c else "measure" if m else "withhold"))
        assert len(measured_only) == len(train) + len(train) // 10
        assert len(measured_only) + len(inherited) == len(train) + len(train) * 6 // 10
        yield method, {**measured_only, **inherited}
        yield method + "_measured", measured_only


def summarize(prop, model, errors, scaffold):
    groups, index = np.unique(scaffold, return_inverse=True)
    sizes = np.bincount(index)
    totals = np.column_stack([np.bincount(index, weights=e) for e in errors.T])
    rng = np.random.default_rng(SEED)
    draws = np.empty((DRAWS, errors.shape[1]))
    for i in range(DRAWS):
        counts = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
        draws[i] = (counts @ totals) / (counts @ sizes)
    means = errors.mean(axis=0)
    rows = []
    for col, strategy in enumerate(STRATEGIES):
        row = dict(property=prop, model=model, strategy=strategy, n=len(errors),
                   scaffolds=len(groups), mae=means[col])
        suffix = "_measured" if strategy.endswith("_measured") else ""
        comparisons = {"vs_similarity": "similarity" + suffix,
                       "vs_same_requests": strategy + "_measured",
                       "vs_anchors": "anchors"}
        for name, ref in comparisons.items():
            if ref in STRATEGIES:
                k = STRATEGIES.index(ref)
                lo, hi = np.quantile(draws[:, col] - draws[:, k], [.025, .975])
                row.update({name: means[col] - means[k], name + "_lo": lo, name + "_hi": hi})
            else:
                row.update({name: "", name + "_lo": "", name + "_hi": ""})
        rows.append(row)
    return rows


def evaluate(prop, actions, predictions):
    rows = test_rows(prop)
    scaffolds = {r[end]: r["scaffold"] for r in rows for end in ("parent", "child")}
    ids = sorted(scaffolds)
    index = {key: i for i, key in enumerate(ids)}
    assert len(ids) == 2 * len(rows)
    endpoints = {r["identity"]: r for r in read(DEST / "endpoints.csv") if r["property"] == prop}
    values = {key: float(endpoints[key]["value"]) for key in ids}
    x = np.zeros((len(ids), 2048))
    for i, key in enumerate(ids):
        x[i, list(fingerprint(endpoints[key]["smiles"]).GetOnBits())] = 1.
    fold = {s: int(digest("triage-downstream-v1", s), 16) % 5 for s in set(scaffolds.values())}
    estimates = np.full((len(ids), len(STRATEGIES), len(REGRESSORS)), np.nan)
    for j in range(5):
        train = [r for r in rows if fold[r["scaffold"]] != j]
        held = [i for i, key in enumerate(ids) if fold[scaffolds[key]] == j]
        for name, labels in training_sets(prop, j, train, values, actions):
            keys = sorted(labels)
            assert all(fold[scaffolds[k]] != j for k in keys)
            y = np.array([labels[k] for k in keys])
            fitted = prediction([index[k] for k in keys], held, x, y)
            estimates[held, STRATEGIES.index(name), :] = fitted
    assert np.isfinite(estimates).all()
    summary = []
    for m, model in enumerate(REGRESSORS):
        for i, key in enumerate(ids):
            predictions.append(dict(property=prop, model=model, identity=key, scaffold=scaffolds[key],
                                    fold=fold[scaffolds[key]], observed=values[key],
                                    **dict(zip(STRATEGIES, estimates[i, :, m]))))
        errors = np.abs(estimates[:, :, m] - np.array([values[k] for k in ids])[:, None])
        summary.extend(summarize(prop, model, errors, [scaffolds[k] for k in ids]))
    return summary


def main():
    actions, predictions, summary = [], [], []
    for prop in PROPERTIES:
        summary.extend(evaluate(prop, actions, predictions))
        print(f"Finished {prop}", flush=True)
    write("training_actions.csv", actions)
    write("predictions.csv", predictions)
    write("downstream.csv", summary)


if __name__ == "__main__":
    main()
