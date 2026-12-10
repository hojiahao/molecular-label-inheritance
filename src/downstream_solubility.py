"""Measure how copying a solubility label changes predictions on held-out scaffolds."""
import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import DataStructs

from chemistry import fingerprint

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DEST = OUT / "downstream_solubility"
RULES = ("anchors", "similarity_copy", "history_copy", "hash_copy",
         "similarity_measured", "history_measured")


def read(path):
    with path.open() as handle:
        yield from csv.DictReader(handle)


def write(name, rows):
    with (DEST / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def assign(salt, value):
    raw = hashlib.sha256(f"solubility-downstream-{salt}-v1|{value}".encode()).digest()
    return int.from_bytes(raw[:8], "big")


def main():
    DEST.mkdir(exist_ok=True)
    scores = [r for r in read(OUT / "source_ranking/direct_pair_cases.csv")
              if r["panel"] == "Sanford-Burnham"]
    ids = sorted({r[col] for r in scores for col in ("parent", "child")})
    used = set(ids)
    endpoints = {r["identity"]: r for r in read(OUT / "source_extension/endpoints.csv")
                 if r["identity"] in used}
    assert len(scores) == 7672 and len(endpoints) == len(ids)
    assert all(r["qualifier"] == "=" for r in endpoints.values())
    scaffold = {i: endpoints[i]["scaffold"] for i in ids}
    folds = {i: assign("fold", scaffold[i]) % 5 for i in ids}
    is_anchor = {i: assign("role", i) % 2 == 0 for i in ids}
    fp = {i: fingerprint(endpoints[i]["smiles"]) for i in ids}
    y = {i: float(endpoints[i]["log_bound"]) for i in ids}
    donors = defaultdict(list)
    for row in scores:
        a, b = row["parent"], row["child"]
        assert scaffold[a] == scaffold[b]
        if is_anchor[a] == is_anchor[b]:
            continue
        anchor, child = (a, b) if is_anchor[a] else (b, a)
        donors[child].append((-float(row["similarity"]), anchor,
                              float(row["rank_transform_history"])))
    nominations = {child: min(options) for child, options in donors.items()}
    predictions, fold_rows, selections = [], [], []
    for fold in range(5):
        anchors = [i for i in ids if is_anchor[i] and folds[i] != fold]
        available = [i for i in nominations if folds[i] != fold]
        budget = math.ceil(len(available) / 2)
        sort_keys = {
            "similarity": lambda i: (*nominations[i][:2], i),
            "history": lambda i: (nominations[i][2], *nominations[i][:2], i),
            "hash": lambda i: (assign("control", i), i),
        }
        selected = {key: set(sorted(available, key=fn)[:budget]) for key, fn in sort_keys.items()}
        for child in sorted(available):
            s, parent, risk = nominations[child]
            selections.append(dict(fold=fold, anchor=parent, child=child, fingerprint_similarity=-s,
                                   history_score=risk, wrong_copy=int(abs(y[parent]-y[child]) > 1),
                                   **{key: int(child in keep) for key, keep in selected.items()}))
        training = sorted(set(anchors).union(*selected.values()))
        tests = [i for i in ids if folds[i] == fold]
        assert {scaffold[i] for i in tests}.isdisjoint(scaffold[i] for i in training)
        masks, labels = {}, {}
        for rule in RULES:
            method = rule.split("_")[0]
            extra = selected.get(method, set())
            masks[rule] = np.array([is_anchor[i] or i in extra for i in training])
            labels[rule] = np.array([y[nominations[i][1]] if i in extra and rule.endswith("_copy")
                                     else y[i] for i in training])
        training_fps = [fp[i] for i in training]
        block = []
        for i in tests:
            sim = np.asarray(DataStructs.BulkTanimotoSimilarity(fp[i], training_fps))
            order = np.argsort(-sim, kind="stable")
            row = dict(fold=fold, identity=i, scaffold=scaffold[i], observed=y[i])
            for rule in RULES:
                neighbors = order[masks[rule][order]][:5]
                row[rule] = float(labels[rule][neighbors].mean())
            block.append(row)
        for rule in RULES:
            mae = np.mean([abs(r[rule] - r["observed"]) for r in block])
            fold_rows.append(dict(fold=fold, rule=rule, measured_anchors=len(anchors),
                                  nominees=len(available), added=0 if rule=="anchors" else budget,
                                  test_molecules=len(tests), mae=mae))
        predictions.extend(block)
    assert len(predictions) == len(ids) == len({r["identity"] for r in predictions})
    write("predictions.csv", predictions)
    write("selections.csv", selections)
    write("folds.csv", fold_rows)
    errors = np.array([[abs(r[k]-r["observed"]) for k in RULES] for r in predictions])
    _, group = np.unique([r["scaffold"] for r in predictions], return_inverse=True)
    counts = np.bincount(group)
    totals = np.stack([np.bincount(group, weights=col) for col in errors.T], axis=1)
    rng = np.random.default_rng(41091)
    draws = []
    for _ in range(2000):
        sample = rng.integers(len(counts), size=len(counts))
        draws.append(totals[sample].sum(axis=0)/counts[sample].sum())
    effects = np.asarray(draws)
    effect_bounds = np.quantile(effects-effects[:,[0]], [0.025, 0.975], axis=0)
    rows = [dict(rule=rule, test_molecules=len(ids), test_scaffolds=len(counts),
                 mae=errors[:,j].mean(), delta_mae=errors[:,j].mean()-errors[:,0].mean(),
                 delta_low=effect_bounds[0,j], delta_high=effect_bounds[1,j])
            for j, rule in enumerate(RULES)]
    write("summary.csv", rows)


if __name__ == "__main__":
    main()
