"""Rank identically accepted test candidates using only development labels."""

import csv
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from rdkit import DataStructs
from chemistry import fingerprint
from audit import write

OUT = Path(__file__).resolve().parents[1] / "outputs"


def transform(r):
    return tuple(sorted((r["parent_fragment"], r["child_fragment"])))


def main():
    with (OUT / "pairs.csv").open() as f:
        rows = list(csv.DictReader(f))
    train = [r for r in rows if r["split"] == "dev"]
    train_scaffolds = {r["scaffold"] for r in train}
    hist = defaultdict(list)
    values = {}
    for r in train:
        hist[transform(r)].append(int(r["error_gt_1"]))
        for end in ["parent", "child"]:
            values[r[end]] = (r[end + "_smiles"], float(r[end + "_logs"]))
    global_rate = sum(int(r["error_gt_1"]) for r in train) / len(train)
    train_ids = sorted(values)
    train_fps = [fingerprint(values[k][0]) for k in train_ids]

    @lru_cache(None)
    def knn(smi):
        sim = DataStructs.BulkTanimotoSimilarity(fingerprint(smi), train_fps)
        near = sorted(range(len(sim)), key=lambda i: -sim[i])[:5]
        return sum(values[train_ids[i]][1] for i in near) / len(near)

    panels = defaultdict(list)
    for r in rows:
        if r["split"] == "dev" or int(r["accepted_070"]) != 1:
            continue
        h = hist.get(transform(r), [])
        sim = float(r["similarity"])
        scores = dict(
            similarity=-sim,
            transform_history=(sum(h) + 5 * global_rate) / (len(h) + 5),
            predicted_delta=abs(knn(r["parent_smiles"]) - knn(r["child_smiles"])),
        )
        panels[r["panel"]].append(
            dict(r, **{"rank_" + k: x for k, x in scores.items()}, history_support=len(h))
        )
    result = []
    for panel, rr in panels.items():
        for name in ["similarity", "transform_history", "predicted_delta"]:
            ranked = sorted(
                rr,
                key=lambda r: (r["rank_" + name], -float(r["similarity"]), r["parent"], r["child"]),
            )
            for cvg in [0.25, 0.5, 0.75, 1.0]:
                n = math.ceil(cvg * len(rr))
                kept = ranked[:n]
                errors = sum(int(r["error_gt_1"]) for r in kept)
                result.append(
                    dict(
                        panel=panel,
                        ranker=name,
                        target_coverage=cvg,
                        accepted_before=len(rr),
                        kept=n,
                        realized_coverage=n / len(rr),
                        errors=errors,
                        risk=errors / n,
                        seen_transforms=sum(r["history_support"] > 0 for r in kept),
                        novel_scaffolds=sum(r["scaffold"] not in train_scaffolds for r in kept),
                    )
                )
    write("ranking.csv", result)
    write("ranking_cases.csv", [r for rr in panels.values() for r in rr])


if __name__ == "__main__":
    main()
