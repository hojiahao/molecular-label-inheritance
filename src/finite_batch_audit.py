"""Replay one-sided exact checks of the remaining copies at fixed assay cost.

The ranking and audit allocation are fixed before sampling. Each row averages
over all simple random samples, conditional on the archived finite population.
The 95% bound applies to one design, not to a choice made after seeing samples.
"""
import argparse
import csv
import io
from collections import defaultdict
from functools import lru_cache
from math import comb

from remeasure_design import OUT, count_interval, read


@lru_cache(maxsize=None)
def remaining_upper(population, audits, observed):
    """One-sided 95% upper count among the unaudited pairs."""
    _, upper = count_interval(population, audits, observed, 0, tail_denominator=20)
    return upper - observed


def replay(population, errors, audits):
    copies = population - audits
    if not (0 <= errors <= population and 0 <= audits < population):
        raise ValueError("Invalid population, error count or number of audit slots")
    total = comb(population, audits)
    mass = covered = upper_sum = released = bad_release = 0
    for observed in range(max(0, audits - (population - errors)), min(audits, errors) + 1):
        ways = comb(errors, observed) * comb(population - errors, audits - observed)
        upper = remaining_upper(population, audits, observed)
        remaining = errors - observed
        mass += ways
        covered += ways * (remaining <= upper)
        upper_sum += ways * upper
        # Illustrative ceiling of one error in five. Release all copies or none.
        if 5 * upper <= copies:
            released += ways
            bad_release += ways * (5 * remaining > copies)
    if mass != total or 20 * covered < 19 * total or 20 * bad_release > total:
        raise ArithmeticError("Invalid finite-population coverage")
    return dict(expected_errors=errors * copies / population,
                mean_upper_rate=upper_sum / (copies * total), coverage=covered / total,
                release_at_20pct=released / total, unsafe_release_at_20pct=bad_release / total)


def experiment():
    directory = OUT / "calibrated_pairs"
    panels = defaultdict(list)
    for row in read(directory / "heldout.csv"):
        panels[row["endpoint"]].append(row)
    baseline = {(r["endpoint"], r["method"]): int(r["errors"])
                for r in read(directory / "risk.csv") if r["shortlist"] == "60" and r["measure"] == "10"}
    for endpoint, rows in panels.items():
        # heldout.csv stores negative Tanimoto similarity as a risk score.
        shortlist = sorted(rows, key=lambda r: (float(r["similarity"]), r["parent"], r["child"]))
        shortlist = shortlist[:len(rows) * 6 // 10]
        budget = len(rows) // 10
        for method in ("similarity", "local", "pair_lr", "pair_lgb"):
            ranked = sorted(shortlist, key=lambda r: (float(r[method]), r["parent"], r["child"]),
                            reverse=True)
            for fraction in (0, 25, 50, 75, 100):
                audits = budget * fraction // 100
                targeted = budget - audits
                pool = ranked[targeted:]
                errors = sum(int(r["error"]) for r in pool)
                if not audits and errors != baseline[endpoint, method]:
                    raise ValueError(f"Queue mismatch for {endpoint} and {method}")
                measures = replay(len(pool), errors, audits)
                yield dict(endpoint=endpoint, method=method, budget=budget,
                           audit_pct=fraction, targeted=targeted, audits=audits,
                           pool=len(pool), pool_errors=errors, copies=len(pool) - audits,
                           **{key: f"{value:.10f}" for key, value in measures.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare replay with the archived CSV")
    args = parser.parse_args()
    rows = list(experiment())
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    output = OUT / "finite_batch_audit" / "summary.csv"
    if args.check:
        if output.read_text() != stream.getvalue():
            raise ValueError("Finite-batch audit differs from the archived values")
    else:
        output.parent.mkdir(exist_ok=True)
        output.write_text(stream.getvalue())
    print(f"{len(rows)} finite-batch designs, minimum coverage {min(float(r['coverage']) for r in rows):.6f}")


if __name__ == "__main__":
    main()
