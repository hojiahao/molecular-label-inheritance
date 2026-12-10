"""Audit the solubility manuscript against archived pair-level and prediction-level data."""
import csv
import hashlib
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DEST = OUT / "integrity_audit"


def read(name):
    with (OUT / name).open() as handle:
        return list(csv.DictReader(handle))


def write(name, rows):
    with (DEST / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def audit_pairs():
    screened = []
    totals = Counter()
    accepted = Counter()
    errors = Counter()
    sources = {}
    for r in read("pairs.csv") + read("source_extension/pairs.csv"):
        panel = r["panel"]
        if panel == "AqSolDB":
            panel += " " + r["split"]
        totals[panel] += 1
        wrong = abs(float(r["parent_logs"]) - float(r["child_logs"])) > 1
        assert wrong == bool(int(r["error_gt_1"]))
        if float(r["similarity"]) >= .70:
            accepted[panel] += 1
            errors[panel] += wrong
        for col in ("parent", "child"):
            assert sources.setdefault(r[col], panel) == panel
    for panel in sorted(totals):
        screened.append(dict(panel=panel, candidates=totals[panel], accepted=accepted[panel],
                             errors=errors[panel]))
    write("point_pairs.csv", screened)

    costs = Counter()
    for r in read("source_ranking/direct_pair_cases.csv"):
        for method in ("similarity", "transform_history", "direct_pair"):
            if int(r["selected_"+method]):
                costs[r["panel"], method, "kept"] += 1
                costs[r["panel"], method, "errors"] += int(r["error_gt_1"])
    for r in read("source_ranking/direct_pair_half.csv"):
        p, method = r["panel"], r["method"]
        assert costs[p, method, "kept"] == int(r["kept"])
        assert costs[p, method, "errors"] == int(r["errors"])


    archive = defaultdict(list)
    for r in read("source_ranking/cases.csv"):
        if r["setting"] == "external":
            archive[r["panel"]].append(r)
    ranks = []
    for panel in ("AstraZeneca", "Biogen", "Sanford-Burnham"):
        for method in ("similarity", "aq_transform_history", "aq_predicted_delta",
                       "aq_kernel_delta", "aq_kernel_disagreement"):
            rows = archive[panel]
            ordered = sorted(rows, key=lambda r: (float(r["rank_"+method]),
                             -float(r["similarity"]), r["parent"], r["child"]))
            keep = ordered[:(len(rows)+1)//2]
            ranks.append(dict(panel=panel, method=method, kept=len(keep),
                              errors=sum(int(r["error_gt_1"]) for r in keep)))
        ranks.append(dict(panel=panel, method="direct_pair", kept=costs[panel,"direct_pair","kept"],
                          errors=costs[panel,"direct_pair","errors"]))
    write("equal_budget_rankings.csv", ranks)


def audit_limits():
    # Compare a tenfold concentration ratio directly in mass/MW, avoiding rounding logs.
    ends = {r["identity"]: r for r in read("source_extension/endpoints.csv")}
    raw = {i: (Decimal(r["value_ug_ml"]), Decimal(r["mw_g_mol"])) for i, r in ends.items()}
    with (ROOT/"data/raw/pubchem1996/AID1996.csv").open() as handle:
        primary = {r["PUBCHEM_SID"]: r for r in csv.DictReader(handle) if r["PUBCHEM_RESULT_TAG"].isdigit()}
    for r in ends.values():
        deposit = primary[r["sid"]]
        assert r["qualifier"] == (deposit["Solubility at pH 7.4_Qualifier_Mean"] or "=")
        assert Decimal(r["value_ug_ml"]) == Decimal(deposit["Solubility at pH 7.4_Mean"])
    decisions = read("source_ranking/censored_selection.csv")
    witnesses = {r["identity"]: r for r in read("source_ranking/censored_witness_values.csv")}
    status = Counter()
    changed = []
    votes = Counter()
    for row in decisions:
        left, right = row["parent"], row["child"]
        lm, lw = raw[left]
        rm, rw = raw[right]
        low_mass, high_mass = lm*rw, rm*lw
        low_q, high_q = ends[left]["qualifier"], ends[right]["qualifier"]
        if low_mass > high_mass:
            low_mass, high_mass, low_q, high_q = high_mass, low_mass, high_q, low_q
        point_pair = high_q == low_q == "="
        can_separate = low_q in ("<", "=") and high_q in (">", "=")
        wrong = can_separate and (high_mass > 10*low_mass or
                                  (high_mass == 10*low_mass and not point_pair))
        # Only two point values can bound the difference from above here: any single
        # strictly censored log endpoint ranges to infinity in one direction.
        s = "error" if wrong else ("within" if point_pair else "unresolved")
        status[(row["outcome"], s)] += 1
        if s != row["outcome"]:
            changed.append(dict(parent=left, child=right, parent_sid=ends[left]["sid"],
                                child_sid=ends[right]["sid"], closed=row["outcome"], strict=s))
        for case in ("history_lower", "history_higher"):
            observed = []
            for i in (left, right):
                b = Decimal(ends[i]["log_bound"])
                q = ends[i]["qualifier"]
                if q == "=":
                    observed.append(b)
                    continue
                v = Decimal(witnesses[i][case])
                assert (v > b if q == ">" else v < b) and abs(v-b) <= Decimal("1.000000000000002")
                observed.append(v)
            wrong_copy = abs(observed[0]-observed[1]) > 1
            assert s == "unresolved" or (s == "error") == wrong_copy
            for method in ("similarity", "transform_history"):
                if int(row[method]):
                    votes[case, method] += wrong_copy
    assert len(changed) == 1
    write("boundary_pairs.csv", changed)
    write("detection_limits.csv", [dict(closed=a, strict=b, count=n)
                                   for (a, b), n in sorted(status.items())])
    for r in read("source_ranking/censored_witnesses.csv"):
        assert votes[r["completion"], "similarity"] == int(r["similarity_errors"])
        assert votes[r["completion"], "transform_history"] == int(r["history_errors"])


def audit_predictions():
    rows = read("downstream_solubility/predictions.csv")
    assert len(rows) == len({r["identity"] for r in rows}) == 10077
    folds = {}
    for r in rows:
        assert folds.setdefault(r["scaffold"], r["fold"]) == r["fold"]
    for r in read("downstream_solubility/summary.csv"):
        mae = np.mean([abs(float(v["observed"])-float(v[r["rule"]])) for v in rows])
        assert abs(mae-float(r["mae"])) < 1e-12
    _, group = np.unique([r["scaffold"] for r in rows], return_inverse=True)
    group_size = np.bincount(group)
    counts = len(group_size)
    assert counts == 2835
    test_fold = {r["identity"]: r["fold"] for r in rows}
    for r in read("downstream_solubility/selections.csv"):
        assert test_fold[r["anchor"]] != r["fold"] and test_fold[r["child"]] != r["fold"]
    output = []
    for method in ("similarity", "history"):
        loss_difference = []
        for r in rows:
            y = float(r["observed"])
            copy_loss = abs(float(r[method+"_copy"]) - y)
            measured_loss = abs(float(r[method+"_measured"]) - y)
            loss_difference.append(copy_loss - measured_loss)
        sums = np.bincount(group, weights=loss_difference)
        samples = []
        rng = np.random.default_rng(41091)
        for _ in range(2000):
            index = rng.integers(counts, size=counts)
            samples.append(sums[index].sum()/group_size[index].sum())
        low, high = np.quantile(samples, [.025, .975])
        output.append(dict(selector=method, molecules=len(rows), scaffolds=counts,
                           mae_copy_minus_measured=np.mean(loss_difference), lower=low, upper=high))
    write("matched_recipient_contrasts.csv", output)


def audit_generator():
    import json
    folder = OUT / "generated_replay"
    seal = json.loads((folder/"proposal_seal.json").read_text())
    for filename, digest in seal["sha256"].items():
        assert hashlib.sha256((folder/filename).read_bytes()).hexdigest() == digest
    rows = read("generated_replay/lookups.csv")
    assert len(rows) == len({(r["parent"], r["child_smiles"]) for r in rows}) == 9239
    points = [r for r in rows if r["child_qualifier"] == "=" and r["exact_abs_delta"]]
    assert len(points) == 251 and sum(float(r["exact_abs_delta"]) > 1 for r in points) == 21


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    audit_pairs()
    audit_limits()
    audit_predictions()
    audit_generator()
