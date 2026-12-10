"""Paired risk–coverage curves from archived external predictions, without refitting."""
import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from uncertainty import ordering

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "outputs" / "source_ranking"
DEST = ROOT / "outputs" / "external_risk_coverage"
METHODS = ("similarity", "transform_history", "direct_pair")
PERCENT = np.array([10, 25, 50, 75, 100])
SEED, DRAWS = 20261209, 2000


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    with (DEST / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def endpoint_components(rows):
    # All endpoints in one component use the lexicographically smallest identity
    # as their cluster label, independent of input order.
    parent = {}
    def find(key):
        while parent.setdefault(key, key) != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    for row in rows:
        left, right = sorted((find(row["parent"]), find(row["child"])))
        parent[right] = left
    ids = [find(r["parent"]) for r in rows]
    assert ids == [find(r["child"]) for r in rows]
    return ids


def paired_draws(rows, cluster_labels, ranks):
    labels, group = np.unique(cluster_labels, return_inverse=True)
    n = len(labels)
    probs = np.full(n, 1 / n)
    counts = np.ones(n, dtype=int)
    errors = np.array([int(r["error_gt_1"]) for r in rows])
    result = np.empty((DRAWS + 1, len(METHODS), len(PERCENT)))
    rng = np.random.default_rng(SEED)
    for d in range(DRAWS + 1):
        if d:
            counts = rng.multinomial(n, probs)
        weights = counts[group]
        k = (weights.sum() * PERCENT + 99) // 100
        for m, order in enumerate(ranks):
            ranked_w = weights[order]
            prefix_w = np.cumsum(ranked_w)
            prefix_errors = np.cumsum(ranked_w * errors[order])
            # Each budget may stop partway through duplicate pairs from resampled clusters.
            cut = np.searchsorted(prefix_w, k, side="left")
            keep_errors = prefix_errors[cut] - (prefix_w[cut] - k) * errors[order[cut]]
            result[d, m] = keep_errors / k
    assert np.all(result[:, :, -1] == result[:, :1, -1])
    return result


def main():
    archive = read(SCORES / "direct_pair_cases.csv")
    panels = defaultdict(list)
    for r in archive:
        panels[r["panel"]].append(r)
    assert set(panels) == {"Sanford-Burnham", "AstraZeneca", "Biogen"}
    old_counts = {(r["panel"], r["method"]): (int(r["errors"]), int(r["kept"]))
                  for r in read(SCORES / "direct_pair_half.csv")}
    old_ci = {(r["panel"],r["reference"],r["comparator"]): r
              for r in read(SCORES / "direct_pair_intervals.csv")}
    estimates, deltas, diagnostics = [], [], []
    for panel, rows in sorted(panels.items()):
        comps = endpoint_components(rows)
        scaffolds = [r["scaffold"] for r in rows]
        assert len({(c, s) for c,s in zip(comps,scaffolds)}) == len(set(comps))
        degrees = Counter(r[k] for r in rows for k in ("parent", "child"))
        assert all(r["parent"] != r["child"] for r in rows)
        assert len({tuple(sorted((r["parent"],r["child"]))) for r in rows}) == len(rows)
        groups = {"endpoint_component": comps, "scaffold": scaffolds}
        diagnostics.append(dict(panel=panel, pairs=len(rows), distinct_endpoints=len(degrees),
                                reused_endpoints=sum(n>1 for n in degrees.values()),
                                max_pairs_for_one_endpoint=max(degrees.values()),
                                endpoint_components=len(set(comps)), largest_component_pairs=max(Counter(comps).values()),
                                scaffolds=len(set(scaffolds)), largest_scaffold_pairs=max(Counter(scaffolds).values())))
        ranks = [np.asarray(ordering(rows, method)) for method in METHODS]
        draws = {unit: paired_draws(rows, labels, ranks) for unit,labels in groups.items()}
        for m, method in enumerate(METHODS):
            for i, percentage in enumerate(PERCENT):
                kept = (int(percentage)*len(rows)+99)//100
                order = ranks[m][:kept]
                selected = [rows[j] for j in order]
                errors = sum(int(r["error_gt_1"]) for r in selected)
                if percentage == 50:
                    assert (errors, kept) == old_counts[panel, method]
                    assert set(order) == {j for j,r in enumerate(rows) if int(r["selected_"+method])}
                record = dict(panel=panel, target_percent=int(percentage), method=method, screened=len(rows),
                              kept=kept, errors=errors, realized_retention=kept/len(rows), risk=errors/kept,
                              selected_unique_endpoints=len({r[k] for r in selected for k in ("parent", "child")}))
                for unit, sample in draws.items():
                    assert np.isclose(sample[0,m,i],record["risk"])
                    low, high = np.quantile(sample[1:,m,i], [.025, .975])
                    record[unit+"_025"], record[unit+"_975"] = low, high
                estimates.append(record)
        for ref, alt in itertools.combinations(range(len(METHODS)), 2):
            for i, pc in enumerate(PERCENT):
                record = dict(panel=panel, target_percent=int(pc), reference=METHODS[ref],
                              comparator=METHODS[alt], kept=(int(pc)*len(rows)+99)//100)
                for unit, sample in draws.items():
                    diff = sample[:,alt,i] - sample[:,ref,i]
                    record["risk_difference"] = diff[0]
                    low, high = np.quantile(diff[1:], [.025,.975])
                    record[unit+"_025"],record[unit+"_975"] = low, high
                    if unit == "scaffold" and pc == 50 and METHODS[alt] == "direct_pair":
                        old = old_ci[panel, METHODS[ref], METHODS[alt]]
                        assert np.allclose([diff[0],low,high], [float(old[c]) for c in
                            ("difference","bootstrap_025","bootstrap_975")],rtol=0,atol=1e-13)
                deltas.append(record)
    DEST.mkdir(parents=True,exist_ok=True)
    save("risk.csv", estimates)
    save("paired_differences.csv", deltas)
    save("cluster_sizes.csv", diagnostics)
    sources = [SCORES / "direct_pair_cases.csv", SCORES / "direct_pair_half.csv",
               SCORES / "direct_pair_intervals.csv", ROOT / "protocol" / "external_risk_coverage.md",
               Path(__file__)]
    hashes = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    manifest = dict(numpy=np.__version__,seed=SEED,draws=DRAWS,intervals="pointwise percentile 95%",
                    old_half_coverage_counts_verified=len(old_counts),
                    old_scaffold_difference_intervals_verified=len(old_ci),input_sha256=hashes)
    (DEST / "run.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__ == "__main__":
    main()
