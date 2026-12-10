"""Inventory additional substance records in the original assay for disputed pairs."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger

from pubchem1996_records import PREFIX, quality
from remeasure_design import ARMS, DEST, ROOT, read


def write(filename, rows, fields):
    with (DEST / filename).open("w", newline="") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    RDLogger.DisableLog("rdApp.warning")
    frame = [r for r in read(DEST/"frame.csv") if r["status_strict"] == "unresolved"]
    compounds = {}
    for row in frame:
        for role in ("parent", "child"):
            ident = row[role+"_isomeric_smiles"]
            compounds[ident] = {"representative_sid": row[role+"_sid"], "identity": row[role]}
    alternate = []
    points = defaultdict(list)
    for raw in read(ROOT/"data/raw/pubchem1996/AID1996.csv"):
        if not raw["PUBCHEM_RESULT_TAG"].isdigit():
            continue
        mol = Chem.MolFromSmiles(raw["PUBCHEM_EXT_DATASOURCE_SMILES"])
        smi = Chem.MolToSmiles(mol) if mol else None
        if smi not in compounds:
            continue
        endpoint = compounds[smi]
        sid = raw["PUBCHEM_SID"]
        if endpoint["representative_sid"] == sid:
            continue
        q = raw[PREFIX+"Qualifier_Mean"] or "="
        item = dict(**endpoint, alternate_sid=sid, cid=raw["PUBCHEM_CID"], qualifier=q,
                    ug_ml=raw[PREFIX+"Mean"], exclusion=quality(raw))
        alternate.append(item)
        if not item["exclusion"] and q == "=":
            points[endpoint["identity"]].append(item)
    fields = ["representative_sid","identity","alternate_sid","cid","qualifier","ug_ml","exclusion"]
    write("alternate_sids.csv", alternate, fields)
    tallies = defaultdict(Counter)
    records = []
    for row in frame:
        p, c = row["parent"], row["child"]
        p_unknown = row["parent_qualifier"] != "="
        c_unknown = row["child_qualifier"] != "="
        has_two_alternates = bool(points[p] and points[c])
        has_one_mixed = bool((p_unknown and not c_unknown and points[p])
                             or (c_unknown and not p_unknown and points[c]))
        record = dict(arm=row["arm"], pair_id=row["pair_id"], selected=row["selected"],
                      original_points=int(not p_unknown)+int(not c_unknown),
                      extra_points_parent=len(points[p]), extra_points_child=len(points[c]),
                      two_eligible_alternate_points=int(has_two_alternates),
                      alternate_plus_comparable_original_point=int(has_one_mixed))
        records.append(record)
        for subset in ["frame", "sample"] if row["selected"] == "1" else ["frame"]:
            tally = tallies[subset,row["arm"]]
            tally["pairs"] += 1
            tally["one_point_one_limit"] += int(p_unknown != c_unknown)
            tally["two_limits"] += int(p_unknown and c_unknown)
            tally["two_other_sid_points"] += int(has_two_alternates)
            tally["one_other_sid_plus_original_point"] += int(has_one_mixed)
    write("alternate_sid_pairs.csv", records, records[0])
    rows = [dict(subset=subset, arm=arm, **tally) for (subset,arm),tally in sorted(tallies.items())]
    write("alternate_sid_summary.csv", rows, rows[0])
    print(f"Other SIDs for {len(compounds)} unresolved compounds: {len(alternate)}")
    print(rows)
    if any(r["two_eligible_alternate_points"] or r["alternate_plus_comparable_original_point"] for r in records):
        raise RuntimeError("Available alternate-SID points require adjudication of the archived identities and intervals.")


if __name__ == "__main__":
    main()
