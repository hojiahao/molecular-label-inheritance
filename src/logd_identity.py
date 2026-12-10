"""Build raw identity sets for measuring overlap with earlier solubility cohorts."""
import csv
from pathlib import Path

from rdkit import Chem, RDLogger

from audit import RAW
from pubchem1996_records import prior_identities

PUBCHEM = "pubchem1996/AID1996.csv"
PRIOR_NAMES = [f"dataset-{s}.csv" for s in "ABCDEFGHI"] + [
    "BigSolDBv2.2.csv", "ADME_public_set_3521.csv", "CHEMBL3301364.csv", PUBCHEM]


def source_identities():
    by_source = prior_identities()
    with (RAW / PUBCHEM).open() as stream:
        smiles = {r["PUBCHEM_EXT_DATASOURCE_SMILES"] for r in csv.DictReader(stream)
                  if r["PUBCHEM_RESULT_TAG"].isdigit()}
    counts = set()
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        counts.add(Chem.MolToInchiKey(mol).split("-")[0])
        if "." in smi:
            for frag in Chem.GetMolFrags(mol, asMols=True):
                if any(a.GetAtomicNum() == 6 for a in frag.GetAtoms()):
                    counts.add(Chem.MolToInchiKey(frag).split("-")[0])
    by_source[PUBCHEM] = counts
    return by_source


def main(path):
    by_source = source_identities()
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "connectivity"])
        for src, keys in sorted(by_source.items()):
            writer.writerows((src, key) for key in sorted(keys))


if __name__ == "__main__":
    import sys
    RDLogger.DisableLog("rdApp.warning")
    main(Path(sys.argv[1]))
