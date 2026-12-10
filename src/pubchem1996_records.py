"""Freeze the source-exclusive study partition, compound records and matched repeats."""
import csv
import json
import math
from collections import Counter, defaultdict

import numpy as np
from rdkit import Chem

from audit import RAW, OUT, read
from chemistry import structure
from fetch_pubchem1996 import fetch

DEST = OUT / "source_extension"
PREFIX = "Solubility at pH 7.4_"
EXACT = {"", "="}
COMMENTS = {"", "below loq",
            "measured solubility is greater than 75% dose concentration, actual solubility may be higher"}
REPEAT_FIELDS = ("comparison", "identity", "sid_1", "sid_2",
                 "first_ug_ml", "second_ug_ml", "abs_delta_log10")


def save(name, rows, fields=None):
    rows = iter(rows)
    first = next(rows, None)
    if fields is None:
        if first is None:
            raise ValueError("Header required for empty table")
        fields = first.keys()
    with (DEST / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fields, lineterminator="\n")
        writer.writeheader()
        if first is not None:
            writer.writerow(first)
        writer.writerows(rows)


def prior_identities():
    by_source = {}
    for source in [f"dataset-{letter}.csv" for letter in "ABCDEFGHI"] + [
        "BigSolDBv2.2.csv", "ADME_public_set_3521.csv", "CHEMBL3301364.csv"
    ]:
        keys = set()
        structures = set()
        for row in read(source):
            if source == "BigSolDBv2.2.csv" and (row["SMILES_Solvent"] != "O" or row["Solvent"].lower() != "water"):
                continue
            if row.get("InChIKey"):
                keys.add(row["InChIKey"].split("-")[0])
            smi = row.get("SMILES", row.get("canonical_smiles", row.get("SMILES_Solute")))
            structures.add(smi)
        for smi in structures:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            keys.add(Chem.MolToInchiKey(mol).split("-")[0])
            if "." in smi:
                for frag in Chem.GetMolFrags(mol, asMols=True):
                    if any(a.GetAtomicNum() == 6 for a in frag.GetAtoms()):
                        keys.add(Chem.MolToInchiKey(frag).split("-")[0])
        by_source[source] = keys
    return by_source


def quality(row):
    if row["Test Concentration_1"] != "200" or row["Test Concentration_2"] not in {"", "200"}:
        return "different_dose"
    if any(row[PREFIX + "Comment_" + i].strip().lower() not in COMMENTS for i in ["1", "2"]):
        return "sample_comment"
    q = row[PREFIX + "Qualifier_Mean"]
    if q not in {"", "=", "<", ">"}:
        return "unknown_mean_qualifier"
    if q in EXACT and any(row[PREFIX + "Qualifier_" + i] not in EXACT for i in ["1", "2"]):
        return "mean_masks_censored_repeat"
    val = row[PREFIX + "Mean"]
    if not val or not math.isfinite(float(val)) or float(val) <= 0:
        return "invalid_concentration"
    return ""


def compare(scheme, key, sid, other_sid, a, b):
    return dict(zip(REPEAT_FIELDS, [scheme, key, sid, other_sid, a, b, abs(math.log10(a / b))]))


def main():
    DEST.mkdir(exist_ok=True)
    fetch()
    prior = prior_identities()
    forbidden = set().union(*prior.values())
    print("Prior study identities collected", flush=True)
    stereo = {}
    ambiguous = set()
    all_keys = set()
    reasons = Counter()
    raw_qualifiers = Counter()
    representatives = {}
    repeat_by_sid = {}
    repeat_across = defaultdict(list)
    with (RAW / "pubchem1996/AID1996.csv").open() as file:
        for r in csv.DictReader(file):
            if not r["PUBCHEM_RESULT_TAG"].isdigit():
                continue
            raw_qualifiers[r[PREFIX + "Qualifier_Mean"]] += 1
            info = structure(r["PUBCHEM_EXT_DATASOURCE_SMILES"])
            if info is None:
                reasons["invalid_structure"] += 1
                continue
            key, smi, scaffold, weight = info
            all_keys.add(key)
            if stereo.setdefault(key, smi) != smi:
                ambiguous.add(key)
            if key in forbidden:
                reasons["previous_connectivity"] += 1
                continue
            if not scaffold:
                reasons["ineligible_structure_or_empty_scaffold"] += 1
                continue
            reason = quality(r)
            if reason:
                reasons[reason] += 1
                continue
            reasons["eligible_before_identity_collapse"] += 1
            sid = int(r["PUBCHEM_SID"])
            q = r[PREFIX + "Qualifier_Mean"] or "="
            mass = float(r[PREFIX + "Mean"])
            row = dict(identity=key, smiles=smi, scaffold=scaffold, sid=sid, cid=r["PUBCHEM_CID"],
                       result_tag=r["PUBCHEM_RESULT_TAG"], mw_g_mol=weight, qualifier=q, value_ug_ml=mass,
                       log_bound=math.log10(mass) - 3 - math.log10(weight))
            if key not in representatives or sid < representatives[key]["sid"]:
                representatives[key] = row
            first, second = r[PREFIX + "1"], r[PREFIX + "2"]
            if r[PREFIX + "Qualifier_1"] in EXACT and first and float(first) > 0:
                repeat_across[key].append((sid, float(first)))
                if second and r[PREFIX + "Qualifier_2"] in EXACT and float(second) > 0:
                    a, b = float(first), float(second)
                    if abs((a + b) / 2 - mass) <= 0.11:
                        if key not in repeat_by_sid or sid < repeat_by_sid[key]["sid_1"]:
                            repeat_by_sid[key] = compare(
                                "within_SID_inferred_second_unit", key, sid, sid, a, b)
    for key in ambiguous:
        representatives.pop(key, None)
    assert not forbidden.intersection(representatives)
    rows = sorted(representatives.values(), key=lambda r: r["identity"])
    save("endpoints.csv", rows)
    repeats = [r for k, r in sorted(repeat_by_sid.items()) if k in representatives]
    for k, values in sorted(repeat_across.items()):
        if k in representatives and len(values) >= 2:
            (a, va), (b, vb) = sorted(values)[:2]
            repeats.append(compare("different_SIDs_same_structure", k, a, b, va, vb))
    save("repeats.csv", repeats, REPEAT_FIELDS)
    noise = {}
    for mode in ["within_SID_inferred_second_unit", "different_SIDs_same_structure"]:
        v = np.array([r["abs_delta_log10"] for r in repeats if r["comparison"] == mode])
        noise[mode] = dict(n=len(v), median=float(np.median(v)) if len(v) else None,
                           q95=float(np.quantile(v, .95)) if len(v) else None, gt_1=int((v > 1).sum()))
    result = dict(raw_substances=sum(raw_qualifiers.values()), raw_distinct_connectivities=len(all_keys),
                  raw_qualifiers=raw_qualifiers, raw_source_overlaps={
                      k: len(v & all_keys) for k, v in prior.items()},
                  previous_keys_union=len(forbidden), previous_keys_overlapping=len(forbidden & all_keys),
                  first_exclusion_reason_rows=reasons, ambiguous_keys_all=len(ambiguous),
                  eligible_identities=len(rows), retained_qualifiers=Counter(r["qualifier"] for r in rows),
                  repeatability=noise)
    (DEST / "record_counts.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
