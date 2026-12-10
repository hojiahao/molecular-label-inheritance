"""Cross-check original deposited isomeric structures against public records and count same-assay pairs."""
import csv
import functools
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/remeasure_chembl"
OUT = ROOT / "outputs/remeasure_chembl"


def write_csv(name, fields, rows):
    with (OUT / name).open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_rows(name, delimiter=","):
    with name.open(newline="") as stream:
        yield from csv.DictReader(stream, delimiter=delimiter)


@functools.lru_cache(maxsize=None)
def identity(smi):
    if not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    key = Chem.MolToInchiKey(mol)
    smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    unassigned = any(x.specified == Chem.StereoSpecified.Unspecified
                     for x in Chem.FindPotentialStereo(mol))
    single = "." not in smi and not any(a.GetFormalCharge()
                                        for a in mol.GetAtoms() if a.GetAtomicNum() in {3, 11, 19})
    return key, smi, not unassigned and single


def compilation(path, source):
    for row in read_rows(path, delimiter="\t"):
        yield dict(source=source, assay=row.get("DocumentID", ""), smi=row.get("SMILES_ORI"),
                   accession=row.get("ID", row.get("Name", "")), description=row.get("Assay Description", ""),
                   value=row.get("Response", row.get("Solubility", "")), relation="original relation requires verification",
                   units="curated log10 mol/L", standard_type="solubility", document=row.get("DocumentID", ""))


def activities(paths, source, descriptions):
    for path in sorted(paths):
        for row in json.loads(path.read_bytes())["activities"]:
            aid = row["assay_chembl_id"]
            yield dict(source=source, assay=aid, smi=row["canonical_smiles"],
                       accession=str(row["activity_id"]), description=descriptions.get(aid, {}).get("description", ""),
                       value=row["standard_value"], relation=row["standard_relation"], units=row["standard_units"],
                       standard_type=row["standard_type"], document=row["document_chembl_id"])


def main():
    RDLogger.DisableLog("rdApp.*")
    OUT.mkdir(exist_ok=True, parents=True)
    pairs = [r for r in read_rows(ROOT/"outputs/disagreement_followup/frame.csv")
             if r["status_strict"] == "unresolved"]
    targets = {}
    for r in pairs:
        for side in ("parent", "child"):
            k = r[side]
            targets[k] = (r[f"{side}_full_inchikey"], r[f"{side}_isomeric_smiles"])
    assert len(pairs) == 2932 and len(targets) == 4836
    assay_paths = list(RAW.glob("assay_ordered*")) + list(RAW.glob("identity_assays*"))
    descriptions = {r["assay_chembl_id"]: r for p in assay_paths for r in json.loads(p.read_bytes())[
        "assays"]}
    for pattern, expected in [("assay_ordered_*.json", 3), ("keyquery_*.json", 57), ("solub_*.json", 56), ("activities_*.json", 31), ("identity_assays_*.json", 1)]:
        if len(list(RAW.glob(pattern))) != expected:
            raise ValueError(f"Incomplete frozen search snapshot: {pattern}")
    datasets = [("chembl_kinetic_description", activities(RAW.glob("activities_*.json"), "chembl_kinetic_description", descriptions)),
                ("chembl_target_identity", activities(RAW.glob("solub_*.json"), "chembl_target_identity", descriptions))]
    for filename, name in [("kinetic.tab", "compilation_kinetic"), ("apparent.tab", "compilation_apparent")]:
        datasets.append((name, compilation(RAW/filename, name)))
    endpoints = []
    endpoints_by_source = {}
    for source, rows in datasets:
        levels = defaultdict(lambda: defaultdict(set))
        for rec in rows:
            ident = identity(rec["smi"])
            if ident is None:
                continue
            key, smi, unambiguous = ident
            k = key.split("-")[0]
            if k not in targets:
                continue
            levels["connectivity"][k].add(rec["assay"])
            exact = (key, smi) == targets[k]
            if exact:
                levels["full_key_and_isomeric_smiles"][k].add(rec["assay"])
                if unambiguous:
                    levels["unambiguous_exact_structure"][k].add(rec["assay"])
            endpoints.append(dict(rec, identity=k, full_key=key, matching_isomeric_structure=int(exact),
                                  no_unspecified_stereochemistry=int(unambiguous)))
        endpoints_by_source[source] = levels
    epfields = ["source", "assay", "accession", "identity", "full_key", "matching_isomeric_structure", "no_unspecified_stereochemistry",
                "value", "relation", "units", "standard_type", "document", "smi", "description"]
    write_csv("candidate_endpoint_records.csv", epfields, endpoints)
    groups = []
    pair_rows = []
    for source, levels in endpoints_by_source.items():
        for level in ["connectivity", "full_key_and_isomeric_smiles", "unambiguous_exact_structure"]:
            compounds = levels[level]
            for arm in ("history_only", "similarity_only"):
                for draw in (False, True):
                    pool = [r for r in pairs if r["arm"] == arm and (not draw or r["selected"] == "1")]
                    one = both = same = 0
                    for rec in pool:
                        left = compounds.get(rec["parent"], set())
                        right = compounds.get(rec["child"], set())
                        one += bool(left or right)
                        both += bool(left and right)
                        same += bool(left & right)
                        if (not draw and level == "unambiguous_exact_structure" and left and right):
                            pair_rows.append(dict(source=source, arm=arm, pair_id=rec["pair_id"], parent=rec["parent"],
                                                  child=rec["child"], shared_assays="|".join(
                                                      sorted(left & right)),
                                                  parent_assays="|".join(sorted(left)), child_assays="|".join(sorted(right)), selected=rec["selected"]))
                    groups.append(dict(source=source, match_level=level, arm=arm, cohort="draw" if draw else "all", pairs=len(pool),
                                       unique_endpoints_matched=len(
                                           set(compounds) & {r[side] for r in pool for side in ("parent", "child")}),
                                       at_least_one=one, both_any_assays=both, both_same_assay_or_document=same))
    write_csv("coverage.csv", groups[0], groups)
    write_csv("candidate_complete_pairs.csv", ["source", "arm", "pair_id", "parent",
              "child", "shared_assays", "parent_assays", "child_assays", "selected"], pair_rows)
    (RAW/"retrieved.sha256").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n" for p in sorted(
        RAW.iterdir()) if p.is_file() and not p.name.endswith((".part", ".sha256"))))
    print("Sources", list(endpoints_by_source), "endpoint records",
          len(endpoints), "complete pairs", len(pair_rows))


if __name__ == "__main__":
    main()
