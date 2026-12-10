"""Replay the follow-up design on molecules with actually observed numerical readings."""
import csv
from collections import Counter
from fractions import Fraction
from math import ceil, comb, sqrt
from pathlib import Path

from disagreement_cap import error_bounds, save

OUT = Path(__file__).resolve().parents[1] / "outputs"


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def mask(value, low, high):
    if value < low:
        return 0, low, True, True
    if value > high:
        return high, float("inf"), True, True
    return value, value, False, False


def distribution(population, errors, sample):
    ways = comb(population, sample)
    for observed in range(max(0, sample + errors - population), min(errors, sample) + 1):
        yield observed, comb(errors, observed) * comb(population-errors, sample-observed) / ways


def masked_panels():
    """Yield the locked masks, ascertainable counts and held-back outcomes."""
    pairs = [r for r in read("source_ranking/direct_pair_cases.csv") if r["panel"] == "Sanford-Burnham"]
    target_ids = {r[k] for r in pairs for k in ("parent","child")}
    values = {r["identity"]: Fraction(r["value_ug_ml"]) / Fraction(r["mw_g_mol"])
              for r in read("source_extension/endpoints.csv") if r["qualifier"] == "="}
    calibration = sorted(v for k,v in values.items() if k not in target_ids)
    kept = sum(int(r["selected_similarity"]) for r in pairs)
    assert len(target_ids) == 10077 and len(pairs) == 7672 and kept == 3836
    for tail_pct in (10,20):
        low = calibration[ceil(len(calibration) * Fraction(tail_pct,100)) - 1]
        high = calibration[ceil(len(calibration) * Fraction(100-tail_pct,100)) - 1]
        counts = Counter()
        for r in pairs:
            arm = int(r["selected_transform_history"]) - int(r["selected_similarity"])
            if not arm:
                continue
            a,b = (values[r[k]] for k in ("parent","child"))
            known_low, known_high = error_bounds(mask(a,low,high), mask(b,low,high))
            # Infinite lower endpoints are never used. Physical concentrations are positive.
            true_error = int(a > 10*b or b > 10*a)
            assert known_low <= true_error <= known_high and true_error == int(r["error_gt_1"])
            counts[arm,"all_errors"] += true_error
            counts[arm,"known_errors"] += known_low
            if known_low != known_high:
                counts[arm,"unresolved"] += 1
                counts[arm,"unresolved_errors"] += true_error
        base = counts[1,"known_errors"] - counts[-1,"known_errors"]
        truth = counts[1,"all_errors"] - counts[-1,"all_errors"]
        assert truth == -51
        yield tail_pct, len(calibration), low, high, kept, counts, base, truth


def main():
    summary = []
    for tail_pct, calibration_size, low, high, kept, counts, base, truth in masked_panels():
        for budget in (50,100,200):
            nh, ns = (counts[arm,"unresolved"] for arm in (1,-1))
            h, s = min(budget,nh), min(budget,ns)
            win, tie, variance, mean, mass = 0.,0.,0.,0.,0.
            for a,pa in distribution(nh, counts[1,"unresolved_errors"], h):
                for b,pb in distribution(ns, counts[-1,"unresolved_errors"], s):
                    w = pa*pb
                    numerator = base*h*s + a*nh*s - b*ns*h
                    estimated = numerator / (h*s)
                    win += w * (numerator < 0)
                    tie += w * (numerator == 0)
                    variance += w * (estimated-truth)**2
                    mean += w * estimated
                    mass += w
            assert abs(mass-1)<1e-9 and abs(mean-truth)<1e-8
            summary.append(dict(tail_percent=tail_pct,calibration_molecules=calibration_size,
                                lower_window_mol_L=float(low)/1000,upper_window_mol_L=float(high)/1000,
                                kept=kept,unresolved_history=nh,unresolved_similarity=ns,
                                budget_per_arm=budget,actual_history=h,actual_similarity=s,
                                truth_diff=truth,expected_diff=mean,sd_percentage_points=sqrt(variance)*100/kept,
                                probability_correct_sign=win,probability_tie=tie))
    dest=OUT/"disagreement_masked_control";dest.mkdir(exist_ok=True)
    save(dest/"design_check.csv",summary)
    for row in summary:
        print(row['tail_percent'],row['unresolved_history'],row['unresolved_similarity'],row['budget_per_arm'],
              round(row['sd_percentage_points'],3),round(row['probability_correct_sign'],4))


if __name__ == "__main__":
    main()
