"""Control-concordance and tolerance sensitivity for the source-exclusive AID 1996 replay."""

import csv
import hashlib
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "outputs" / "source_extension"
RANKING = ROOT / "outputs" / "source_ranking"
OUT = ROOT / "outputs" / "assay_control"
RAW = ROOT / "data" / "raw" / "pubchem1996" / "AID1996.csv"
CONTROL = "Solubility of Astemizole at pH 7.4_"
STRATA = ("le_1.25", "between_1.25_and_2", "ge_2", "unusable_control")
TOLERANCES = (0.5, 1.0, 1.5, 2.0)
N_BOOT = 2000
SEED = 20261209


def read(path):
    with path.open() as file:
        yield from csv.DictReader(file)


def write(name, rows):
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def control_stratum(left, right):
    q1, v1 = left
    q2, v2 = right
    if q1 not in ("", "=") or q2 not in ("", "=") or not v1 or not v2:
        return "unusable_control", ""
    a, b = sorted((Decimal(v1), Decimal(v2)))
    if not a.is_finite() or not b.is_finite() or a <= 0:
        return "unusable_control", ""
    # Decimal multiplication keeps a ratio of exactly 1.25 or 2 on the frozen boundary.
    if b <= Decimal("1.25") * a:
        group = "le_1.25"
    elif b < 2 * a:
        group = "between_1.25_and_2"
    else:
        group = "ge_2"
    return group, float(b / a)


def make_pairs():
    controls = {}
    for r in read(RAW):
        if r["PUBCHEM_RESULT_TAG"] == "RESULT_UNIT":
            assert r[CONTROL + "1"] == "MICROGR_PER_ML"
        if r["PUBCHEM_RESULT_TAG"].isdigit():
            controls[r["PUBCHEM_SID"]] = (r[CONTROL + "Qualifier_1"], r[CONTROL + "1"])

    def key(r): return (r["parent"], r["child"])
    all_masks = {key(r): r for r in read(RANKING / "censored_selection.csv")}
    exact_masks = {
        key(r): r for r in read(RANKING / "direct_pair_cases.csv") if r["panel"] == "Sanford-Burnham"
    }
    result = []
    for r in read(STUDY / "interval_pairs.csv"):
        if float(r["similarity"]) < 0.7:
            continue
        k = key(r)
        ar, br = controls[r["parent_sid"]], controls[r["child_sid"]]
        group, fold = control_stratum(ar, br)
        is_exact = r["parent_qualifier"] == r["child_qualifier"] == "="
        assert (k in exact_masks) == is_exact
        source = all_masks[k]
        assert r["outcome_at_1"] == source["outcome"]
        result.append(dict(
            parent=k[0], child=k[1], parent_sid=r["parent_sid"], child_sid=r["child_sid"],
            scaffold=r["scaffold"], control_stratum=group, control_fold=fold,
            control_parent_qualifier=ar[0], control_parent_ug_ml=ar[1],
            control_child_qualifier=br[0], control_child_ug_ml=br[1],
            exact=int(is_exact), min_delta=float(r["min_abs_delta"]), max_delta=float(r["max_abs_delta"]),
            all_similarity_half=int(source["similarity"]), all_history_half=int(source["transform_history"]),
            exact_similarity_half=int(exact_masks[k]["selected_similarity"]) if is_exact else 0,
            exact_history_half=int(exact_masks[k]["selected_transform_history"]) if is_exact else 0))
    assert len(result) == len(all_masks) == 15415
    assert sum(r["exact"] for r in result) == len(exact_masks) == 7672
    return result


def summary(name, stratum, cohort, tau):
    point = [r for r in cohort if r["exact"]]
    limited = [r for r in cohort if not r["exact"]]
    point_errors = sum(r["min_delta"] > tau for r in point)
    limited_errors = sum(r["min_delta"] > tau for r in limited)
    limited_within = sum(r["max_delta"] <= tau for r in limited)
    unresolved = len(limited) - limited_errors - limited_within
    errors = point_errors + limited_errors
    return dict(selection=name, control_stratum=stratum, tolerance=tau, selected=len(cohort),
                exact_n=len(point), exact_errors=point_errors, exact_risk=point_errors/len(point) if point else "",
                censored_n=len(limited), censored_definite_errors=limited_errors,
                censored_definite_within=limited_within, censored_unresolved=unresolved,
                all_definite_errors=errors, all_definite_within=len(cohort)-errors-unresolved,
                all_risk_lower=errors/len(cohort) if cohort else "",
                all_risk_upper=(errors+unresolved)/len(cohort) if cohort else "")


def risk_contrast(name, cohort):
    counts = defaultdict(lambda: [0, 0, 0, 0])
    arm = {"le_1.25": 0, "ge_2": 2}
    for r in cohort:
        if r["exact"] and r["control_stratum"] in arm:
            offset = arm[r["control_stratum"]]
            counts[r["scaffold"]][offset] += r["min_delta"] > 1
            counts[r["scaffold"]][offset + 1] += 1
    arr = np.array([counts[k] for k in sorted(counts)])
    e0, n0, e1, n1 = arr.sum(axis=0)
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(N_BOOT//50):
        sample = arr[rng.integers(len(arr), size=(50, len(arr)))].sum(axis=1)
        valid = sample[(sample[:, 1] > 0) & (sample[:, 3] > 0)]
        values.extend(valid[:, 2] / valid[:, 3] - valid[:, 0] / valid[:, 1])
    lo, hi = np.quantile(values, [0.025, 0.975])
    return dict(selection=name, tolerance=1, close_n=int(n0), close_errors=int(e0),
                discordant_n=int(n1), discordant_errors=int(e1), risk_difference=e1/n1-e0/n0,
                bootstrap_lower=lo, bootstrap_upper=hi, scaffolds=len(arr),
                scaffolds_spanning_both=int(np.sum((arr[:, 1] > 0) & (arr[:, 3] > 0))),
                valid_draws=len(values))


def main():
    OUT.mkdir(exist_ok=True)
    pairs = make_pairs()
    write("pairs.csv", pairs)
    cohorts = {"unranked": pairs}
    for label in ("all_similarity_half", "all_history_half", "exact_similarity_half", "exact_history_half"):
        cohorts[label] = [r for r in pairs if r[label]]
        assert len(cohorts[label]) == (7708 if label.startswith("all_") else 3836)
    rows = []
    for name, cohort in cohorts.items():
        strata = {g: [r for r in cohort if r["control_stratum"] == g] for g in STRATA}
        assert sum(map(len, strata.values())) == len(cohort)
        for group, subset in {"all": cohort, **strata}.items():
            rows.extend(summary(name, group, subset, tau) for tau in TOLERANCES)
    write("tolerance_by_control.csv", rows)
    contrasts = [risk_contrast(k, v) for k, v in cohorts.items()]
    write("risk_contrast.csv", contrasts)
    files = [RAW, STUDY/"interval_pairs.csv", RANKING/"censored_selection.csv",
             RANKING/"direct_pair_cases.csv", ROOT/"protocol/assay_control.md"]
    meta = dict(input_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                seed=SEED, draws=N_BOOT, numpy=np.__version__,
                retained_pair_counts={k: len(v) for k, v in cohorts.items()})
    (OUT/"run.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(contrasts[0])
    print([(r["tolerance"], r["exact_errors"], r["exact_n"], r["all_risk_lower"], r["all_risk_upper"])
           for r in rows if r["selection"] == "unranked" and r["control_stratum"] == "all"])


if __name__ == "__main__":
    main()
