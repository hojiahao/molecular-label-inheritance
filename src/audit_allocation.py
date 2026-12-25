"""Plan the smallest uniform audit able to certify through h observed errors.

The planner sees counts and a requested guarantee only. The retrospective
evaluation uses the same disjoint shortlist and rank order as finite_batch_audit.
"""
import argparse
import csv
import io
from functools import lru_cache
from collections import defaultdict

from finite_batch_audit import OUT, read, remaining_upper, replay


@lru_cache(maxsize=None)
def required_audits(copies, budget, ceiling_percent, tolerate):
    if copies < 1 or budget < 0 or not 0 <= ceiling_percent <= 100 or tolerate < 0:
        raise ValueError("Invalid sample size or risk criterion")
    for m in range(tolerate, budget + 1):
        if all(100 * remaining_upper(copies + m, m, x) <= ceiling_percent * copies
               for x in range(tolerate + 1)):
            return m
    return None


def evaluate():
    panels = defaultdict(list)
    for row in read(OUT / "calibrated_pairs" / "heldout.csv"):
        panels[row["endpoint"]].append(row)
    for endpoint, rows in panels.items():
        # The stored similarity column is negative similarity.
        shortlist = sorted(rows, key=lambda r: (float(r["similarity"]), r["parent"], r["child"]))
        shortlist = shortlist[:len(rows) * 6 // 10]
        budget = len(rows) // 10
        copies = len(shortlist) - budget
        for tolerated in (0, 1, 2):
            audits = required_audits(copies, budget, 20, tolerated)
            for method in ("local", "pair_lgb"):
                row = dict(endpoint=endpoint, method=method, budget=budget, copies=copies,
                           ceiling_pct=20, tolerate=tolerated, feasible=int(audits is not None),
                           audits=audits, targeted=None, expected_errors=None,
                           release_probability=None, unsafe_release_probability=None)
                if audits is not None:
                    ranked = sorted(shortlist, key=lambda r: (
                        float(r[method]), r["parent"], r["child"]), reverse=True)
                    pool = ranked[budget - audits:]
                    assert len(pool) == copies + audits
                    result = replay(len(pool), sum(int(r["error"]) for r in pool), audits)
                    row.update(targeted=budget - audits, expected_errors=result["expected_errors"],
                               release_probability=result["release_at_20pct"],
                               unsafe_release_probability=result["unsafe_release_at_20pct"])
                yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = list(evaluate())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    output = OUT / "finite_batch_audit" / "allocation.csv"
    if args.check:
        if output.read_text() != buf.getvalue():
            raise ValueError("Audit allocation differs from archived results")
    else:
        output.parent.mkdir(exist_ok=True)
        output.write_text(buf.getvalue())
    print(buf.getvalue())
