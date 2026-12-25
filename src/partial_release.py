"""Exact finite-batch replay with score-ranked partial release.

Choose the ranking, audit allocation, core size and error ceiling before sampling.
The audit upper count covers all allowed expansions of this core at once. It
does not justify picking a design after inspecting the audit or evaluation set.
"""
import argparse
import csv
import io
from collections import defaultdict
from itertools import accumulate
from math import comb

from finite_batch_audit import OUT, read, remaining_upper


def release_size(core, fringe, upper, ceiling_pct):
    """Largest defensible release if every unaudited fringe label could be wrong."""
    if core < 1 or fringe < 0 or not 0 <= upper <= core or not 0 <= ceiling_pct < 100:
        raise ValueError("Invalid core, fringe, upper count or error ceiling")
    slack = ceiling_pct * core - 100 * upper
    if slack < 0:
        return 0
    return core + min(fringe, slack // (100 - ceiling_pct))


def exact_yield(core, audits, pool_errors, fringe_errors, ceiling_pct):
    """Average the decision over every audit draw, using evaluation labels only to score."""
    population = core + audits
    if audits < 0 or not 0 <= pool_errors <= population:
        raise ValueError("Invalid audit parameters")
    if any(error not in (0, 1) for error in fringe_errors):
        raise ValueError("Fringe labels must be binary")
    extra_errors = list(accumulate(fringe_errors, initial=0))
    total = comb(population, audits)
    mass = uncovered = released = unsafe = failed_core = 0
    issued = mistakes = safe_issued = 0
    for observed in range(max(0, pool_errors - core), min(audits, pool_errors) + 1):
        ways = comb(pool_errors, observed) * comb(population - pool_errors, audits - observed)
        mass += ways
        upper = remaining_upper(population, audits, observed)
        size = release_size(core, len(fringe_errors), upper, ceiling_pct)
        # Only the scorer knows the true number of remaining errors.
        remaining = pool_errors - observed
        uncovered += ways * (remaining > upper)
        if not size:
            continue
        errors = remaining + extra_errors[size - core]
        released += ways
        issued += ways * size
        mistakes += ways * errors
        failed_core += ways * (100 * remaining > ceiling_pct * core)
        if 100 * errors > ceiling_pct * size:
            unsafe += ways
        else:
            safe_issued += ways * size
    if mass != total or 20 * uncovered > total or max(unsafe, failed_core) > uncovered:
        raise ArithmeticError("Exact finite-sample coverage or release check failed")
    return dict(coverage=1 - uncovered / total,
                release_probability=released / total,
                fixed_core_expected_copies=core * released / total,
                fixed_core_unsafe_probability=failed_core / total,
                expected_copies=issued / total,
                expected_correct_copies=(issued - mistakes) / total,
                expected_copies_in_compliant_releases=safe_issued / total,
                unsafe_release_probability=unsafe / total)


def experiment():
    directory = OUT / "calibrated_pairs"
    panels = defaultdict(list)
    for row in read(directory / "heldout.csv"):
        panels[row["endpoint"]].append(row)
    choices = {r["endpoint"]: r for r in read(directory / "calibration_queue.csv")}
    references = {(r["endpoint"], r["method"], int(r["audit_pct"])): r
                  for r in read(OUT / "finite_batch_audit" / "summary.csv")}
    if panels.keys() != choices.keys():
        raise ValueError("The calibration and evaluation endpoints disagree")
    for endpoint, rows in panels.items():
        choice = choices[endpoint]
        budget = len(rows) // 10
        # In this archive, similarity is stored as a negative score.
        shortlist = sorted(rows, key=lambda r: (float(r["similarity"]), r["parent"], r["child"]))
        shortlist = shortlist[:len(rows) * 6 // 10]
        copies = len(shortlist) - budget
        if (budget, copies) != (int(choice["requests"]), int(choice["copies"])):
            raise ValueError("Shortlist or budget differs from the calibrated queue")
        for arm, method in (("similarity", "similarity"), ("history", "local"),
                            ("calibration_choice", choice["selected"])):
            ranked = sorted(shortlist, key=lambda r: (float(r[method]), r["parent"], r["child"]))
            errors = [int(row["error"]) for row in ranked]
            if arm == "calibration_choice" and sum(errors[:copies]) != int(choice["errors"]):
                raise ValueError("The archived queue ordering has changed")
            for fraction in (25, 50, 75, 100):
                audits = budget * fraction // 100
                # The highest B-m risks are measured directly in every design.
                for size in (50, 75, 100):
                    core = copies * size // 100
                    pool_errors = sum(errors[:core + audits])
                    fringe = errors[core + audits:copies + audits]
                    for ceiling in (10, 20, 30):
                        result = exact_yield(core, audits, pool_errors, fringe, ceiling)
                        reference = references.get((endpoint, method, fraction))
                        if size == 100 and ceiling == 20 and reference is not None:
                            if abs(result["release_probability"] - float(reference["release_at_20pct"])) > 1e-10:
                                raise ValueError("Full release differs from the original audit")
                        yield dict(endpoint=endpoint, arm=arm, method=method, budget=budget,
                                   audit_pct=fraction, targeted=budget - audits, audits=audits,
                                   max_copies=copies, core_pct=size, core=core, pool_errors=pool_errors,
                                   ceiling_pct=ceiling,
                                   **{key: f"{value:.10f}" for key, value in result.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare replay with archived results")
    args = parser.parse_args()
    rows = list(experiment())
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    output = OUT / "finite_batch_audit" / "partial_release.csv"
    if args.check:
        if output.read_text() != buf.getvalue():
            raise ValueError("Partial-release replay differs from the archive")
    else:
        output.write_text(buf.getvalue())
    print(f"{len(rows)} design rows, minimum coverage {min(float(r['coverage']) for r in rows):.6f}")


if __name__ == "__main__":
    main()
