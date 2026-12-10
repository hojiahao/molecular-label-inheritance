"""Replay the frozen selectors on source-held-out and scaffold-held-out assay pairs."""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import rdkit

from audit import OUT
from chemistry import fingerprint
from kernel_sensitivity import kernel
from ranking import transform
from uncertainty import ordering

FRACTIONS = (0.25, 0.5, 0.75, 1.0)
LEARNED = ("transform_history", "predicted_delta", "kernel_delta", "kernel_disagreement")
STRUCTURE = ("panel", "scaffold", "parent", "child", "parent_smiles", "child_smiles",
             "parent_fragment", "child_fragment", "similarity")
SEED = 20261209
B = 2000


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def pair_key(row):
    return row["panel"], row["parent"], row["child"]


def dev_scaffold(scaffold):
    token = ("solubility-scaffold-transfer-v1|" + scaffold).encode()
    return hashlib.sha256(token).digest()[0] % 2 == 0


def budget_sample(items, limit, prefix, key):
    if len(items) <= limit:
        return items
    return sorted(items, key=lambda x: hashlib.sha256((prefix + key(x)).encode()).digest())[:limit]


def ridge_fit(K, y, indices):
    # Same regularization and centering as kernel_sensitivity.predict. Separating
    # fit and prediction lets all test fingerprints be processed in bounded tiles.
    local = K[np.ix_(indices, indices)]
    local.flat[::len(indices) + 1] += 1.0
    yi = y[indices]
    mean = yi.mean()
    return mean, np.linalg.solve(local, yi - mean), indices


def fitted_scores(train, structures):
    """Fit on labeled development rows and predict on a structural projection of test rows."""
    train_values = {}
    edit_flags = defaultdict(list)
    for r in train:
        for end in ("parent", "child"):
            value = (r[end + "_smiles"], float(r[end + "_logs"]))
            assert train_values.setdefault(r[end], value) == value
    history_pairs = budget_sample(train, 2279, "solubility-fitting-pair-v1|",
                                  lambda r: "|".join(sorted((r["parent"], r["child"]))))
    for r in history_pairs:
        edit_flags[transform(r)].append(int(r["error_gt_1"]))
    test_smiles = {}
    for r in structures:
        assert set(r) == set(STRUCTURE)
        for end in ("parent", "child"):
            assert test_smiles.setdefault(r[end], r[end + "_smiles"]) == r[end + "_smiles"]
    assert set(train_values).isdisjoint(test_smiles)
    train_ids = sorted(budget_sample(list(train_values), 1508, "solubility-fitting-identity-v1|",
                                     lambda k: k))
    test_ids = sorted(test_smiles)
    fps = [fingerprint(train_values[k][0]) for k in train_ids]
    y = np.asarray([train_values[k][1] for k in train_ids])
    K = kernel(fps, fps)
    fits = [ridge_fit(K, y, np.arange(len(y)))]
    rng = np.random.default_rng(SEED)
    for _ in range(20):
        inds = np.sort(rng.choice(len(y), size=int(0.8 * len(y)), replace=False))
        fits.append(ridge_fit(K, y, inds))
    del K
    knn = np.empty(len(test_ids))
    predictions = np.empty((len(fits), len(test_ids)))
    for start in range(0, len(test_ids), 64):
        ids = test_ids[start:start + 64]
        X = kernel([fingerprint(test_smiles[k]) for k in ids], fps)
        stop = start + len(ids)
        neighbors = np.argsort(-X, axis=1, kind="stable")[:, :5]
        knn[start:stop] = [sum(float(y[i]) for i in group) / len(group) for group in neighbors]
        for j, (mean, coeff, inds) in enumerate(fits):
            predictions[j, start:stop] = mean + X[:, inds] @ coeff
    krr, ensemble = predictions[0], predictions[1:]
    index = {k: i for i, k in enumerate(test_ids)}
    prior = sum(map(sum, edit_flags.values())) / len(history_pairs)
    result = {}
    for r in structures:
        hist = edit_flags.get(transform(r), ())
        i, j = index[r["parent"]], index[r["child"]]
        result[pair_key(r)] = dict(
            transform_history=(sum(hist) + 5 * prior) / (len(hist) + 5),
            predicted_delta=abs(knn[i] - knn[j]),
            kernel_delta=abs(krr[i] - krr[j]),
            kernel_disagreement=np.std(ensemble[:, i] - ensemble[:, j], ddof=1),
        )
    return result


def projected(rows):
    return [{k: r[k] for k in STRUCTURE} for r in rows]


def evaluate(panel, setting, test, score_sources):
    rows = []
    for r in test:
        row = {k: r[k] for k in ("panel", "parent", "child", "scaffold", "similarity")}
        row.update(setting=setting, rank_similarity=-float(r["similarity"]))
        for source, scores in score_sources.items():
            for method, score in scores[pair_key(r)].items():
                row[f"rank_{source}_{method}"] = score
        observed = abs(float(r["parent_logs"]) - float(r["child_logs"]))
        row["error_gt_1"] = int(observed > 1)
        assert row["error_gt_1"] == int(r["error_gt_1"])
        rows.append(row)
    methods = ["similarity"] + [f"{s}_{m}" for s in score_sources for m in LEARNED]
    ranks = [ordering(rows, m) for m in methods]
    errors = np.array([r["error_gt_1"] for r in rows])
    scaffolds = sorted({r["scaffold"] for r in rows})
    scaffold_index = {k: i for i, k in enumerate(scaffolds)}
    indices = np.array([scaffold_index[r["scaffold"]] for r in rows])
    n_scaffolds = len(scaffolds)
    summary = []
    for method, order in zip(methods, ranks):
        for c in FRACTIONS:
            kept = math.ceil(len(order) * c)
            events = int(errors[order[:kept]].sum())
            summary.append(dict(panel=panel, setting=setting, method=method, coverage=c,
                                eligible=len(order), kept=kept, errors=events, risk=events / kept,
                                screened_scaffolds=n_scaffolds))
    comparisons = [(0, i) for i in range(1, len(methods))]
    if "assay" in score_sources:
        for m in LEARNED:
            comparisons.append((methods.index("aq_" + m), methods.index("assay_" + m)))
    intervals = []
    if n_scaffolds >= 5:
        rng = np.random.default_rng(SEED)
        # One shared sequence of whole-scaffold draws for all methods. Repeated
        # scaffolds contribute repeated copies of their pairs before truncation.
        frequency = np.vstack([np.ones(n_scaffolds, dtype=int), rng.multinomial(
            n_scaffolds, np.full(n_scaffolds, 1 / n_scaffolds), size=B)])
        risks = np.empty((B + 1, len(methods)))
        for start in range(0, B + 1, 100):
            weights = frequency[start:start + 100, indices]
            k = (weights.sum(axis=1) + 1) // 2
            for i, order in enumerate(ranks):
                w = weights[:, order]
                preceding = np.cumsum(w, axis=1) - w
                retained = np.clip(k[:, None] - preceding, 0, w)
                risks[start:start + len(w), i] = (retained @ errors[order]) / k
        for ref, alt in comparisons:
            delta = risks[:, alt] - risks[:, ref]
            lower, upper = np.quantile(delta[1:], [0.025, 0.975])
            intervals.append(dict(panel=panel, setting=setting, reference=methods[ref],
                                  comparator=methods[alt], coverage=0.5, difference=delta[0],
                                  bootstrap_025=lower, bootstrap_975=upper,
                                  screened_scaffolds=n_scaffolds, draws=B))
    return rows, summary, intervals


def partition_counts(panel, setting, training, testing):
    def keys(rows):
        return {r[e] for r in rows for e in ("parent", "child")}
    train_ids, test_ids = keys(training), keys(testing)
    train_scaf, test_scaf = ({r["scaffold"] for r in rs} for rs in (training, testing))
    assert train_ids.isdisjoint(test_ids)
    return dict(panel=panel, training=setting, train_pairs=len(training), train_ids=len(train_ids),
                train_scaffolds=len(train_scaf), fitted_endpoint_ids=min(1508,len(train_ids)),
                fitted_history_pairs=min(2279,len(training)), screened_test_pairs=len(testing),
                screened_test_ids=len(test_ids), screened_test_scaffolds=len(test_scaf),
                shared_ids=len(train_ids & test_ids), shared_scaffolds=len(train_scaf & test_scaf))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, help="New independent measured-pair table")
    parser.add_argument("--output", type=Path, default=OUT / "source_ranking")
    args = parser.parse_args()
    base = OUT / "pairs.csv"
    data = read(base)
    train = [r for r in data if r["split"] == "dev"]
    # BigSolDB has multiple matched source protocols. Keep its count-only analysis
    # outside the same-assay split. AqSolDB G-I lack per-record protocol.
    targets = [r for r in data if r["panel"] in {"AstraZeneca", "Biogen", "BigSolDB"}]
    if args.extension:
        extra = read(args.extension)
        assert all(r["split"] == "external" for r in extra)
        prior_ids = {r[e] for r in data for e in ("parent", "child")}
        assert all(r[e] not in prior_ids for r in extra for e in ("parent", "child"))
        assert {r["panel"] for r in extra}.isdisjoint(r["panel"] for r in data)
        targets += extra
    assert len({pair_key(r) for r in targets}) == len(targets)
    screened = [r for r in targets if int(r["accepted_070"])]
    aq_scores = fitted_scores(train, projected(screened))
    panels = defaultdict(list)
    for r in targets:
        panels[r["panel"]].append(r)
    all_cases, summaries, intervals, partitions = [], [], [], []
    for panel, records in sorted(panels.items()):
        screened = [r for r in records if int(r["accepted_070"])]
        if not screened:
            continue
        settings = [("external", screened, {"aq": aq_scores})]
        partitions.append(partition_counts(panel, "aq_all", train, screened))
        if panel != "BigSolDB":
            assay_train = [r for r in records if dev_scaffold(r["scaffold"])]
            new_scaffolds = [r for r in screened if not dev_scaffold(r["scaffold"])]
            sizes = [len({r["scaffold"] for r in rs}) for rs in (assay_train, new_scaffolds)]
            if min(sizes) >= 5:
                part = partition_counts(panel, "assay_split", assay_train, new_scaffolds)
                assert part["shared_scaffolds"] == 0
                partitions.extend([part, partition_counts(panel, "aq_split", train, new_scaffolds)])
                assay_scores = fitted_scores(assay_train, projected(new_scaffolds))
                settings.append(("scaffold_holdout", new_scaffolds,
                                 {"aq": aq_scores, "assay": assay_scores}))
        for setting, test, sources in settings:
            cases, stats, ci = evaluate(panel, setting, test, sources)
            all_cases.extend(cases)
            summaries.extend(stats)
            intervals.extend(ci)
    # Reconstruct all archived baseline count cells from primary and sensitivity
    # files. References duplicated in those files must agree too.
    cells = {(r["panel"], r["method"], r["coverage"]): (r["kept"], r["errors"])
             for r in summaries if r["setting"] == "external"}
    checks = 0
    for filename in ("ranking.csv", "kernel_sensitivity.csv"):
        for r in read(OUT / filename):
            if r["panel"] in {"Biogen", "AstraZeneca", "BigSolDB"}:
                name = r["ranker"] if r["ranker"] == "similarity" else "aq_" + r["ranker"]
                assert cells[r["panel"], name, float(r["target_coverage"])] == (
                    int(r["kept"]), int(r["errors"])), (filename, r)
                checks += 1
    published_intervals = 0
    measured = {(r["panel"], r["comparator"]): r for r in intervals
                if r["setting"] == "external" and r["reference"] == "similarity"}
    for filename in ("paired_ranking_bootstrap.csv", "kernel_paired_bootstrap.csv"):
        for r in read(OUT / filename):
            if r["coverage"] == "0.5" and r["reference"] == "similarity":
                check = measured[r["panel"], "aq_" + r["comparator"]]
                for field in ("difference", "bootstrap_025", "bootstrap_975"):
                    assert math.isclose(float(r[field]), check[field], abs_tol=1e-13)
                published_intervals += 1
    # Both settings share a single cases file, with empty assay scores when unused.
    ordered = list(dict.fromkeys(k for row in all_cases for k in row))
    cases = [{k: r.get(k, "") for k in ordered} for r in all_cases]
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("cases.csv", cases), ("ranking.csv", summaries),
                           ("paired_half.csv", intervals), ("splits.csv", partitions)):
        write(args.output / filename, rows)
    inputs = [base] + ([args.extension] if args.extension else [])
    files = inputs + [Path(__file__), OUT.parent / "protocol" / "source_ranking.md"]
    hashes = {}
    for path in files:
        resolved = path.resolve()
        name = str(resolved.relative_to(OUT.parent)) if resolved.is_relative_to(OUT.parent) else path.name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    run = dict(python=sys.version.split()[0], rdkit=rdkit.__version__, numpy=np.__version__,
               archive_cells_reproduced=checks, archived_intervals_reproduced=published_intervals,
               seed=SEED, input_and_method_sha256=hashes)
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")


if __name__ == "__main__":
    main()
