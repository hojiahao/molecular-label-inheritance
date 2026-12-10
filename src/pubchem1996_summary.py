"""Estimate study-specific risk, sampling uncertainty and uncertainty from censoring."""
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import rdkit

from pubchem1996_records import DEST, save
from pubchem1996_pairs import PANEL


@dataclass(frozen=True, slots=True)
class Pair:
    a: str
    b: str
    scaffold: str
    similarity: float
    exact: bool
    minimum: float
    maximum: float
    seen_edit: int
    seen_scaffold: int


def cluster_intervals(counts):
    arr = np.array(counts)
    if len(arr) < 5:
        return ["", ""]
    rng = np.random.default_rng(20261209)
    values = []
    for _ in range(40):
        # Use batches to bound memory for many disconnected series.
        chosen = rng.integers(len(arr), size=(50, len(arr)))
        sums = arr[chosen].sum(axis=1)
        values.extend(sums[:, 0] / sums[:, 1])
    return list(np.quantile(values, [.025, .975]))


def exact_summary(rows, cutoff, tolerance, total):
    components = {}

    def find(key):
        while components.setdefault(key, key) != key:
            components[key] = components[components[key]]
            key = components[key]
        return key
    counts_scaffold = defaultdict(lambda: [0, 0])
    counts_component = defaultdict(lambda: [0, 0])
    for r in rows:
        a, b = find(r.a), find(r.b)
        components[b] = a
    near = 0
    disjoint_seen = set()
    disjoint_total = disjoint_errors = 0
    for r in sorted(rows, key=lambda r: (-r.similarity, r.a, r.b)):
        error = r.minimum > tolerance
        for count in (counts_scaffold[r.scaffold], counts_component[find(r.a)]):
            count[0] += error
            count[1] += 1
        near += abs(r.minimum - tolerance) <= .1
        if r.a not in disjoint_seen and r.b not in disjoint_seen:
            disjoint_seen.update([r.a, r.b])
            disjoint_total += 1
            disjoint_errors += error
    errors = sum(v[0] for v in counts_scaffold.values())
    ci_s = cluster_intervals(list(counts_scaffold.values()))
    ci_c = cluster_intervals(list(counts_component.values()))
    return dict(panel=PANEL, cutoff=cutoff, tolerance=tolerance, candidates=total, accepted=len(rows),
                coverage=len(rows)/total, unique_molecules=len(components), scaffolds=len(counts_scaffold),
                components=len(counts_component), errors=errors, risk=errors/len(rows),
                component_lo=ci_c[0], component_hi=ci_c[1], scaffold_lo=ci_s[0], scaffold_hi=ci_s[1],
                endpoint_disjoint_n=disjoint_total, endpoint_disjoint_errors=disjoint_errors,
                boundary_within_010=near)


def main():
    rows = []
    with (DEST / "interval_pairs.csv").open() as f:
        for r in csv.DictReader(f):
            rows.append(Pair(r["parent"], r["child"], r["scaffold"], float(r["similarity"]),
                             r["parent_qualifier"] == r["child_qualifier"] == "=",
                             float(r["min_abs_delta"]), float(r["max_abs_delta"]),
                             int(r["seen_dev_edit"]), int(r["seen_dev_scaffold"])))
    total_exact = sum(r.exact for r in rows)
    out_exact, out_interval = [], []
    for cutoff in [.6, .7, .8]:
        accepted = [r for r in rows if r.similarity >= cutoff]
        exact = [r for r in accepted if r.exact]
        for tau in [.5, 1., 1.5]:
            out_exact.append(exact_summary(exact, cutoff, tau, total_exact))
            errors = sum(r.minimum > tau for r in accepted)
            within = sum(r.maximum <= tau for r in accepted)
            unknown = len(accepted) - errors - within
            lower_scaffolds = defaultdict(lambda: [0, 0])
            upper_scaffolds = defaultdict(lambda: [0, 0])
            for r in accepted:
                for values, error in [(lower_scaffolds, r.minimum > tau), (upper_scaffolds, r.maximum > tau)]:
                    counts = values[r.scaffold]
                    counts[0] += error
                    counts[1] += 1
            lower_ci = cluster_intervals(list(lower_scaffolds.values()))
            upper_ci = cluster_intervals(list(upper_scaffolds.values()))
            out_interval.append(dict(panel=PANEL, cutoff=cutoff, tolerance=tau, candidates=len(rows),
                                     accepted=len(accepted), coverage=len(accepted)/len(rows), unique_molecules=len({k for r in accepted for k in [r.a, r.b]}),
                                     scaffolds=len({r.scaffold for r in accepted}), both_exact=len(exact), accepted_involving_censoring=len(accepted)-len(exact),
                                     definite_errors=errors, definite_within=within, unresolved=unknown, risk_lower=errors /
                                     len(accepted),
                                     risk_upper=(errors+unknown)/len(accepted), lower_scaffold_lo=lower_ci[0], lower_scaffold_hi=lower_ci[1],
                                     upper_scaffold_lo=upper_ci[0], upper_scaffold_hi=upper_ci[1]))
    save("thresholds.csv", out_exact)
    save("censoring.csv", out_interval)
    grouped = defaultdict(list)
    for r in rows:
        if r.exact and r.similarity >= .7:
            for label, value in [("edit", r.seen_edit), ("scaffold", r.seen_scaffold)]:
                grouped[label, value].append(r)
    transfer = []
    for (label, seen), rr in sorted(grouped.items()):
        sc = defaultdict(lambda: [0, 0])
        for r in rr:
            sc[r.scaffold][0] += r.minimum > 1
            sc[r.scaffold][1] += 1
        err = sum(v[0] for v in sc.values())
        lo, hi = cluster_intervals(list(sc.values()))
        transfer.append(dict(panel=PANEL, group=label, seen_in_dev=seen, accepted=len(rr),
                             errors=err, risk=err/len(rr), scaffolds=len(sc), scaffold_lo=lo, scaffold_hi=hi))
    save("transfer.csv", transfer)
    meta = dict(python=sys.version, rdkit=rdkit.__version__, numpy=np.__version__, bootstrap_seed=20261209,
                exact_boundaries_at_1=sum(
                    abs(r.minimum-1) < 1e-12 for r in rows if r.similarity >= .7 and r.exact),
                censored_boundaries_at_1=sum(
                    min(abs(r.minimum-1), abs(r.maximum-1)) < 1e-12 for r in rows if r.similarity >= .7 and not r.exact),
                bootstrap_draws=2000, point_comparisons=total_exact, structural_pairs=len(rows))
    (DEST/"run.json").write_text(json.dumps(meta, indent=2)+"\n")
    for table in [out_exact, out_interval]:
        print(next(r for r in table if r["cutoff"] == .7 and r["tolerance"] == 1), flush=True)
    print(transfer, flush=True)


if __name__ == "__main__":
    main()
