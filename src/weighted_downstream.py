"""Exploratory prediction audit of copied labels at fixed measurement budgets.

Run from the repository with python3 src/weighted_downstream.py. Keep the
ExpansionRx five-fold split and original requests. Restrict the separate
Sanford-Burnham analysis to measured points; one-sided bounds are not labels.
"""
import csv
import gzip

import lightgbm as lgb
import numpy as np
from rdkit import DataStructs
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from assay_triage import History, OUT, digest, load_panels, read
from chemistry import fingerprint
from expansion_budget import DRAWS, SEED, rank_orders, route, test_rows
from expansion_panel import DEST as EXPANSION
from numeric_endpoints import burnham_readouts

DEST = OUT / "weighted_downstream"
BURNHAM = "Sanford-Burnham"
QUEUES = ("local_history", "similarity", "shuffle", "diversity")
MODES = ("measured", "copies", "weighted")
MODELS = ("ridge_cv", "lightgbm")
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


def burnham_panel():
    dev, outcomes = load_panels()
    pool = outcomes["solubility", BURNHAM]
    pairs = {(p.parent, p.child): p for p in pool}
    ids = {key for pair in pairs for key in pair}
    scaffolds = {p.scaffold for p in pool}
    external = History([(p, y) for p, y in dev if p.scaffold not in scaffolds
                        and p.parent not in ids and p.child not in ids])
    base = external.total[1] / sum(external.total.values())
    split = [r for r in read(OUT / "assay_triage/split.csv") if r["source"] == BURNHAM]
    endpoints = {r["identity"]: r for r in burnham_readouts()
                 if r["identity"] in ids and r["qualifier"] == "="}
    observed = [r for r in split if r["parent"] in endpoints and r["child"] in endpoints]
    calibration = [pairs[r["parent"], r["child"]] for r in observed
                   if r["partition"] == "calibrate"]
    assert all(pool[p] in ("error", "within") for p in calibration)
    local = History([(p, int(pool[p] == "error")) for p in calibration])
    testing = [pairs[r["parent"], r["child"]] for r in observed if r["partition"] == "test"]
    assert {p.scaffold for p in calibration}.isdisjoint(p.scaffold for p in testing)
    rows = []
    for p in testing:
        prior = external.risk(p, base)
        rows.append(dict(parent=p.parent, child=p.child, scaffold=p.scaffold,
                         similarity=p.similarity, aq_history=prior, local_history=local.risk(p, prior)))
    return rows, endpoints, "log_bound"


def panel(prop):
    if prop == BURNHAM:
        return burnham_panel()
    endpoints = {r["identity"]: r for r in read(EXPANSION / "endpoints.csv") if r["property"] == prop}
    test = test_rows(prop)
    training = {r["scaffold"] for r in read(EXPANSION / "pairs.csv")
                if r["property"] == prop and r["partition"] == "calibration"}
    assert training.isdisjoint(r["scaffold"] for r in test)
    return test, endpoints, "value"


def diversity_order(rows, shortlist, fps):
    """Max-min child diversity, starting with the least similar eligible edit."""
    kept = shortlist[:len(rows) * 6 // 10]
    candidates = [fps[rows[i]["child"]] for i in kept]
    nearest = np.zeros(len(kept))
    selected = []
    current = len(kept) - 1
    for _ in range(len(rows) // 10):
        selected.append(kept[current])
        similarity = DataStructs.BulkTanimotoSimilarity(candidates[current], candidates)
        nearest = np.maximum(nearest, similarity)
        nearest[current] = np.inf
        current = int(np.argmin(nearest))
    taken = set(selected)
    return np.array(selected + [i for i in shortlist if i not in taken])


def requests(train, fps):
    shortlist, priorities = rank_orders(train)
    priorities["diversity"] = diversity_order(train, shortlist, fps)
    orders = shortlist, {name: priorities[name] for name in QUEUES}
    for method, copies, measured in route(np.ones(len(train), dtype=int), orders, 10):
        assert measured.sum() == len(train) // 10
        assert copies.sum() + measured.sum() == len(train) * 6 // 10
        assert not (copies & measured).any()
        yield method, copies, measured


def tune(x, y, groups):
    """Select one penalty per fixed request list on its real labels only."""
    scores = np.zeros(len(ALPHAS))
    for train, held in GroupKFold(3).split(x, y, groups):
        assert not set(groups[train]) & set(groups[held])
        for i, alpha in enumerate(ALPHAS):
            model = Ridge(alpha, solver="lsqr", tol=1e-6).fit(x[train], y[train])
            scores[i] += np.abs(model.predict(x[held]) - y[held]).sum()
    return ALPHAS[np.argmin(scores)]


def predict(x, y, weight, held, alpha):
    ridge = Ridge(alpha, solver="lsqr", tol=1e-6)
    prediction = ridge.fit(x, y, sample_weight=weight).predict(held)
    params = dict(objective="regression", learning_rate=0.05, num_leaves=15,
                  min_data_in_leaf=8, num_threads=1, seed=SEED, verbosity=-1,
                  deterministic=True, force_col_wise=True)
    trees = lgb.train(params, lgb.Dataset(x, label=y, weight=weight), num_boost_round=100)
    return prediction, trees.predict(held, num_threads=1)


def assess_fold(prop, fold, sample, train, held, fps, index, x, values, groups, audit, actions):
    estimates = []
    for method, copies, measured in requests(train, fps):
        anchors = [r["parent"] for r in train]
        requested = [r["child"] for r, take in zip(train, measured) if take]
        copied = [r for r, take in zip(train, copies) if take]
        real = anchors + requested
        training = [index[k] for k in real] + [index[r["child"]] for r in copied]
        assert len(training) == len(set(training))
        assert set(groups[training]).isdisjoint(groups[held])
        actual = np.array([values[k] for k in real])
        # Each inherited target reads its measured anchor, never the child.
        labels = np.r_[actual, [values[r["parent"]] for r in copied]]
        weights = np.r_[np.ones(len(real)), [1 - float(r["local_history"]) for r in copied]]
        assert np.all((weights > 0) & (weights <= 1))
        alpha = tune(x[training[:len(real)]], actual, groups[training[:len(real)]])
        audit.append(dict(property=prop, sample=sample, fold=fold, queue=method,
                          train_scaffolds=len(set(groups[training])), anchors=len(anchors),
                          requests=len(requested), copies=len(copied), held=len(held),
                          alpha=alpha, mean_copy_weight=weights[len(real):].mean()))
        for row, copy, request in zip(train, copies, measured):
            action = "copy" if copy else "measure" if request else "withhold"
            actions.append(dict(property=prop, sample=sample, fold=fold, method=method,
                                parent=row["parent"], child=row["child"], action=action,
                                local_history=row["local_history"]))
        for mode in MODES:
            n = len(real) if mode == "measured" else len(training)
            weight = weights if mode == "weighted" else np.ones(n)
            estimates.append(predict(x[training[:n]], labels[:n], weight, x[held], alpha))
    return np.array(estimates).T


def summarize(prop, sample, groups, error):
    scaffold, label = np.unique(groups, return_inverse=True)
    sizes = np.bincount(label)
    total = np.column_stack([np.bincount(label, weights=e) for e in error.T])
    # Resample whole held scaffolds together across every queue and model.
    rng = np.random.default_rng(SEED)
    draws = np.empty((DRAWS, error.shape[1]))
    for i in range(DRAWS):
        counts = np.bincount(rng.integers(len(scaffold), size=len(scaffold)), minlength=len(scaffold))
        draws[i] = (counts @ total) / (counts @ sizes)
    means = error.mean(axis=0)
    columns = [(m, q, w) for m in MODELS for q in QUEUES for w in MODES]
    results = []
    for j, (model, queue, mode) in enumerate(columns):
        row = dict(property=prop, sample=sample, model=model, queue=queue, mode=mode,
                   n=len(groups), scaffolds=len(scaffold), mae=means[j])
        comparisons = dict(measured=(queue, "measured"), copies=(queue, "copies"),
                           similarity=("similarity", mode), shuffle=("shuffle", mode),
                           diversity=("diversity", mode))
        for key, (other, policy) in comparisons.items():
            k = columns.index((model, other, policy))
            lo, hi = np.quantile(draws[:, j] - draws[:, k], (0.025, 0.975))
            row.update({"vs_" + key: means[j] - means[k], key + "_lo": lo, key + "_hi": hi})
        results.append(row)
    return results


def fixed_actions(prop, actions):
    def indexed(records):
        return {(int(r["fold"]), r["method"], r["parent"], r["child"]): r["action"]
                for r in records if r["property"] == prop and r["method"] in QUEUES[:3]}
    expected = indexed(read(EXPANSION / "training_actions.csv"))
    assert expected and indexed(actions) == expected


def write(path, rows):
    target = DEST / path
    tmp = target.with_name(target.name + ".partial")
    opener = gzip.open if target.suffix == ".gz" else open
    with opener(tmp, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(target)


def evaluate(prop):
    rows, endpoints, field = panel(prop)
    ids = sorted(k for r in rows for k in (r["parent"], r["child"]))
    assert len(set(ids)) == 2 * len(rows)
    index = {key: i for i, key in enumerate(ids)}
    groups = np.array([endpoints[k]["scaffold"] for k in ids])
    assert all(r["scaffold"] == groups[index[r[k]]] for r in rows for k in ("parent", "child"))
    values = {key: float(endpoints[key][field]) for key in ids}
    fps = {key: fingerprint(endpoints[key]["smiles"]) for key in ids}
    cols = [list(fps[key].GetOnBits()) for key in ids]
    offsets = np.cumsum([0] + [len(bits) for bits in cols])
    x = csr_matrix((np.ones(offsets[-1]), np.concatenate(cols), offsets), shape=(len(ids), 2048))
    fold = {s: int(digest("triage-downstream-v1", s), 16) % 5 for s in set(groups)}
    columns = [m + "_" + q + "_" + w for m in MODELS for q in QUEUES for w in MODES]
    audit, summary, predictions = [], [], []
    for sample in ("full", "quarter"):
        actions = []
        estimates = np.full((len(ids), len(MODELS), len(QUEUES) * len(MODES)), np.nan)
        for j in range(5):
            train_groups = [s for s in fold if fold[s] != j]
            if sample == "quarter":
                train_groups.sort(key=lambda s: digest("weighted-training-v1", s))
                train_groups = train_groups[:len(train_groups) // 4]
            active = set(train_groups)
            train = [r for r in rows if r["scaffold"] in active]
            held = [i for i, s in enumerate(groups) if fold[s] == j]
            estimates[held] = assess_fold(prop, j, sample, train, held, fps, index, x,
                                          values, groups, audit, actions)
            print(prop, sample, "fold", j, "pairs", len(train), flush=True)
        if sample == "full" and prop != BURNHAM:
            fixed_actions(prop, actions)
        assert np.isfinite(estimates).all()
        fitted = estimates.reshape(len(ids), -1)
        errors = np.abs(fitted - np.array([values[k] for k in ids])[:, None])
        summary.extend(summarize(prop, sample, groups, errors))
        for i, key in enumerate(ids):
            predictions.append(dict(property=prop, sample=sample, identity=key, fold=fold[groups[i]],
                                    scaffold=groups[i], observed=values[key],
                                    **dict(zip(columns, fitted[i]))))
        write(f"{prop}-{sample}-actions.csv.gz", actions)
    write(f"{prop}-predictions.csv.gz", predictions)
    write(f"{prop}-folds.csv", audit)
    write(f"{prop}-summary.csv", summary)
    return summary


def main():
    DEST.mkdir(exist_ok=True)
    summary = []
    for prop in ("KSOL", "LogD", BURNHAM):
        summary.extend(evaluate(prop))
    write("summary.csv", summary)


if __name__ == "__main__":
    main()
