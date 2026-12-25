"""Compare copy-risk estimators on the original scaffold-disjoint measurement queues."""
from collections import Counter, defaultdict
import csv
from pathlib import Path

import lightgbm as lgb
import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, rdMolDescriptors
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from assay_triage import OUT, digest, read, load_panels, History
from chemistry import MORGAN
from expansion_budget import auc, take_prefix
from triage_downstream import point_readouts

DEST = OUT / "calibrated_pairs"
SEED = 20261225
ENDPOINTS = ("KSOL", "LogD", "AZ-solubility", "AZ-logD")


def panel(endpoint):
    if endpoint in ("KSOL", "LogD"):
        folder = OUT / "expansion_transfer"
        rows = [r for r in read(folder / "pairs.csv") if r["property"] == endpoint]
        smiles = {r["identity"]: r["smiles"] for r in read(folder / "endpoints.csv")
                  if r["property"] == endpoint}
    else:
        prop = endpoint.removeprefix("AZ-")
        source = "AstraZeneca"
        dev, panels = load_panels()
        cases = panels[prop, source]
        lookup = {(p.parent, p.child): p for p in cases}
        exclude = {s for pair in cases for s in (pair.parent, pair.child)}
        history = History([(p, y) for p, y in dev if {p.parent, p.child}.isdisjoint(exclude)])
        prior = history.total[1] / sum(history.total.values())
        smiles = {s: pair[1] for s, pair in point_readouts(prop, source).items()}
        rows = []
        for r in read(OUT / "assay_triage/split.csv"):
            if (r["source"], r["property"]) != (source, prop):
                continue
            p = lookup[r["parent"], r["child"]]
            assert r["outcome"] in ("within", "error")
            rows.append(dict(r, similarity=p.similarity, fragment1=p.substitution[0],
                             fragment2=p.substitution[1], aq_history=history.risk(p, prior),
                             error=int(r["outcome"] == "error")))
    train = [r for r in rows if r["partition"] in ("calibrate", "calibration")]
    test = [r for r in rows if r["partition"] == "test"]
    assert len({r[end] for r in rows for end in ("parent", "child")}) == 2*len(rows)
    assert set(r["scaffold"] for r in train).isdisjoint(r["scaffold"] for r in test)
    return train, test, smiles


def encode(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid structure")
    features = [Crippen.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol),
                rdMolDescriptors.CalcNumHBD(mol), rdMolDescriptors.CalcNumHBA(mol)]
    return np.array(features), MORGAN.GetFingerprintAsNumPy(mol)


def pair_features(rows, smiles):
    descriptors, bits = [], []
    for r in rows:
        a, x = encode(smiles[r["parent"]])
        b, y = encode(smiles[r["child"]])
        descriptors.append([*abs(a-b), float(r["similarity"])])
        bits.append(np.concatenate((x ^ y, x & y)))
    return np.array(descriptors), csr_matrix(np.stack(bits), dtype=np.float32)


def context_scores(train, query, smoothing=5):
    counts = defaultdict(Counter)
    for r in train:
        counts[r["fragment1"], r["fragment2"]][int(r["error"])] += 1
    estimates, support = [], []
    for r in query:
        group = counts[r["fragment1"], r["fragment2"]]
        n = sum(group.values())
        estimates.append((group[1]+smoothing*float(r["aq_history"]))/(n+smoothing))
        support.append(n)
    return np.array(estimates), np.array(support)


def crossfit(train):
    folds = np.array([int(digest("calibration-only", r["scaffold"]), 16) % 5 for r in train])
    prior = np.full(len(train), np.nan)
    for f in range(5):
        sub = [r for r, j in zip(train, folds) if j != f]
        prior[folds == f] = context_scores(sub, [r for r, j in zip(train, folds) if j == f])[0]
    assert np.isfinite(prior).all()
    return prior


def pair_boost(features, y):
    """Fit on the leading labelled rows and predict the remaining rows."""
    n = len(y)
    params = dict(objective="binary", learning_rate=.05, num_leaves=7, min_data_in_leaf=10,
                  num_threads=1, verbosity=-1, seed=SEED, deterministic=True, force_col_wise=True)
    data = lgb.Dataset(features[:n], label=y)
    model = lgb.train(params, data, num_boost_round=80)
    return model.predict(features[n:], num_threads=1)


def rankers(train, test, smiles):
    n = len(train)
    y = np.array([int(r["error"]) for r in train])
    raw, bits = pair_features(train + test, smiles)
    scores = dict(similarity=-raw[n:, 4], clogp=raw[n:, 0], tpsa=raw[n:, 1],
                  hbd=raw[n:, 2], hba=raw[n:, 3],
                  external=np.array([float(r["aq_history"]) for r in test]))
    scores["local"], support = context_scores(train, test)
    if "local_history" in test[0]:
        np.testing.assert_allclose(scores["local"], [float(r["local_history"]) for r in test])
    for m in (1, 20):
        scores[f"local_{m}"] = context_scores(train, test, m)[0]
    scaled = StandardScaler().fit(raw[:n]).transform(raw)
    features = hstack([csr_matrix(scaled), bits], format="csr")
    models = {"phys_lr": csr_matrix(scaled), "pair_lr": features}
    # Calibration rows use only other scaffolds' labels for the history covariate.
    risk = np.r_[crossfit(train), scores["local"]].reshape(-1, 1)
    risk = StandardScaler().fit(risk[:n]).transform(risk)
    models["fusion_lr"] = hstack([features, risk], format="csr")
    for name, x in models.items():
        learner = LogisticRegression(C=0.1, solver="liblinear", random_state=SEED, max_iter=1000)
        learner.fit(x[:n], y)
        scores[name] = learner.predict_proba(x[n:])[:, 1]
    scores["pair_lgb"] = pair_boost(features, y)
    return scores, support


def compare(rows, scores, labels, shortlist, fraction, replicates):
    order = sorted(range(len(rows)), key=lambda j: (
        -float(rows[j]["similarity"]), rows[j]["parent"], rows[j]["child"]))
    priority = {name: np.array(sorted(range(len(rows)), key=lambda j: (
        values[j], rows[j]["parent"], rows[j]["child"]), reverse=True))
                for name, values in scores.items()}
    groups, inverse = np.unique([r["scaffold"] for r in rows], return_inverse=True)
    rng = np.random.default_rng(SEED)
    stats = np.empty((replicates+1, len(priority)))
    for draw in range(replicates+1):
        if draw == 0:
            weights = np.ones(len(rows), dtype=int)
        else:
            ids = rng.integers(len(groups), size=len(groups))
            weights = np.bincount(ids, minlength=len(groups))[inverse]
        slots = int(weights.sum()) * fraction // 100
        kept = take_prefix(weights, np.asarray(order), int(weights.sum()) * shortlist // 100)
        for k, ranking in enumerate(priority.values()):
            copied = kept - take_prefix(kept, ranking, slots)
            stats[draw, k] = (copied @ labels) / copied.sum()
    delta = stats - stats[:, [list(priority).index("local")]]
    for k, name in enumerate(priority):
        lo, hi = np.quantile(delta[1:, k], [.025, .975]) if replicates else ("", "")
        count = len(rows)*shortlist//100-len(rows)*fraction//100
        yield dict(method=name, shortlist=shortlist, measure=fraction, n=len(rows),
                   auc=auc(scores[name], labels), copies=count, errors=round(stats[0,k]*count),
                   delta_vs_local=delta[0,k], lower=lo, upper=hi)


def save(name, rows):
    with (DEST / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    DEST.mkdir(exist_ok=True)
    summary, predictions = [], []
    for endpoint in ENDPOINTS:
        train, test, smiles = panel(endpoint)
        scores, support = rankers(train, test, smiles)
        labels = np.array([int(r["error"]) for r in test])
        for j, row in enumerate(test):
            predictions.append(dict(endpoint=endpoint, parent=row["parent"], child=row["child"],
                                    scaffold=row["scaffold"], support=support[j], error=labels[j],
                                    **{k: v[j] for k, v in scores.items()}))
        for shortlist in (60, 50, 70):
            for item in compare(test, scores, labels, shortlist, 10, 2000 if shortlist == 60 else 0):
                summary.append(dict(endpoint=endpoint, calibration=len(train), **item))
        print(endpoint, len(train), len(test), [(r["method"], round(r["auc"], 3), r["errors"])
              for r in summary if r["shortlist"] == 60 and r["endpoint"] == endpoint], flush=True)
        save("risk.csv", summary)
        save("heldout.csv", predictions)


if __name__ == "__main__":
    main()
