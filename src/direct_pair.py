"""Fit a symmetric tensor-product pair kernel to absolute measured solubility changes."""
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit import OUT
from chemistry import fingerprint
from kernel_sensitivity import kernel
from source_ranking import pair_key, projected, read, write
from uncertainty import bootstrap, ordering

METHODS = ["similarity", "transform_history", "direct_pair"]
PANELS = {"AstraZeneca", "Biogen", "Sanford-Burnham"}


def pair_block(left, right, a, b):
    # Rows refer to query endpoint similarities against development molecules.
    return 0.5 * (left[:, a] * right[:, b] + left[:, b] * right[:, a])


def fitted_pair_scores(train, queries):
    assert len({tuple(sorted((r["parent"], r["child"]))) for r in train}) == len(train)
    structures = {}
    for r in train:
        for end in ("parent", "child"):
            assert structures.setdefault(r[end], r[end + "_smiles"]) == r[end + "_smiles"]
    ids = sorted(structures)
    idx = {k: i for i, k in enumerate(ids)}
    assert set(ids).isdisjoint(r[end] for r in queries for end in ("parent", "child"))
    assert all("abs_delta" not in r and "parent_logs" not in r and "error_gt_1" not in r
               for r in queries)
    p = np.array([idx[r["parent"]] for r in train])
    q = np.array([idx[r["child"]] for r in train])
    y = np.array([abs(float(r["parent_logs"]) - float(r["child_logs"])) for r in train])
    assert np.array_equal(y, [float(r["abs_delta"]) for r in train])
    dev_fp = [fingerprint(structures[k]) for k in ids]
    single = kernel(dev_fp, dev_fp)
    gram = np.empty((len(y), len(y)))
    for start in range(0, len(y), 96):
        inds = slice(start, start + 96)
        gram[inds] = pair_block(single[p[inds]], single[q[inds]], p, q)
    assert np.allclose(gram, gram.T, atol=1e-14, rtol=0)
    gram.flat[::len(y) + 1] += 1.0
    ymean = y.mean()
    coeff = np.linalg.solve(gram, y - ymean)
    del gram, single
    scores = {}
    for start in range(0, len(queries), 96):
        rows = queries[start:start + 96]
        left, right = [kernel([fingerprint(r[end + "_smiles"]) for r in rows], dev_fp)
                       for end in ("parent", "child")]
        block = pair_block(left, right, p, q)
        assert np.array_equal(block, pair_block(right, left, p, q))
        assert np.array_equal(block, pair_block(left, right, q, p))
        scores.update(zip(map(pair_key, rows), ymean + block @ coeff))
    return scores, len(ids)


def main():
    base = OUT / "pairs.csv"
    extra = OUT / "source_extension" / "pairs.csv"
    reference = OUT / "source_ranking" / "cases.csv"
    data = read(base)
    train = [r for r in data if r["split"] == "dev"]
    test = [r for r in data + read(extra) if r["panel"] in PANELS and int(r["accepted_070"])]
    assert len({pair_key(r) for r in test}) == len(test)
    known_cases = {pair_key(r): r for r in read(reference)
                   if r["setting"] == "external" and r["panel"] in PANELS}
    assert set(known_cases) == {pair_key(r) for r in test}
    scores, identities = fitted_pair_scores(train, projected(test))
    panels = defaultdict(list)
    for r in test:
        known = known_cases[pair_key(r)]
        error = int(abs(float(r["parent_logs"]) - float(r["child_logs"])) > 1)
        assert error == int(known["error_gt_1"]) == int(r["error_gt_1"])
        case = {k: r[k] for k in ("panel", "parent", "child", "similarity", "scaffold")}
        case.update(rank_similarity=-float(r["similarity"]),
                    rank_transform_history=known["rank_aq_transform_history"],
                    rank_direct_pair=scores[pair_key(r)], error_gt_1=error)
        panels[r["panel"]].append(case)
    stats, ci, all_cases = [], [], []
    for panel, rows in sorted(panels.items()):
        n = math.ceil(len(rows) / 2)
        for method in METHODS:
            order = ordering(rows, method)
            kept = set(order[:n])
            errors = sum(rows[i]["error_gt_1"] for i in kept)
            stats.append(dict(panel=panel, method=method, screened=len(rows), kept=n,
                              errors=errors, risk=errors/n))
            for i, row in enumerate(rows):
                row["selected_" + method] = int(i in kept)
        all_cases.extend(rows)
        ci.extend(r for r in bootstrap(rows, METHODS)
                  if r["coverage"] == 0.5 and r["comparator"] == "direct_pair")
    dest = OUT / "source_ranking"
    write(dest / "direct_pair_cases.csv", all_cases)
    write(dest / "direct_pair_half.csv", stats)
    write(dest / "direct_pair_intervals.csv", ci)
    sources = [base, extra, reference, Path(__file__), OUT.parent / "protocol" / "direct_pair.md"]
    hashes = {str(p.resolve().relative_to(OUT.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sources}
    manifest = dict(training_pairs=len(train), training_identities=identities,
                    test_pairs=len(test), common_train_test_identities=0,
                    ridge_penalty=1, paired_bootstrap_draws=2000, inputs_and_method_sha256=hashes)
    (dest / "direct_pair_run.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
