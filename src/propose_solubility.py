"""Generate directional proposals using label-free seed structures and an edit table."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from rdkit import Chem, DataStructs
from chemistry import cuts, fingerprint, structure

FIELDS = ["parent", "parent_smiles", "child", "child_smiles", "scaffold", "core", "old_fragment",
          "new_fragment", "edit_rank", "dev_support", "similarity", "proposal_rank"]


@lru_cache(maxsize=8192)
def attachment_fragment(smiles):
    mol = Chem.MolFromSmiles(smiles)
    dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1:
        raise ValueError(f"Expected one attachment point in {smiles}")
    dummies[0].SetAtomMapNum(1)
    return mol


def attach(core, fragment):
    mol = Chem.molzip(attachment_fragment(core), attachment_fragment(fragment))
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(mol)


def propose(parent, rules):
    key, smiles, scaffold = parent["parent"], parent["smiles"], parent["scaffold"]
    proposals = {}
    for core, old, n_core, capped in cuts(smiles):
        if old not in rules or attach(core, old) != smiles:
            continue
        for rank, replacement, support in rules[old]:
            product = capped if replacement == "H" else attach(core, replacement)
            n_atoms = Chem.MolFromSmiles(product).GetNumHeavyAtoms()
            if 3*n_core < 2*n_atoms:
                continue
            child, canonical, product_scaffold, _ = structure(product)
            if product_scaffold != scaffold or child == key:
                continue
            similarity = DataStructs.TanimotoSimilarity(fingerprint(smiles), fingerprint(canonical))
            row = dict(parent=key, parent_smiles=smiles, child=child, child_smiles=canonical,
                       scaffold=scaffold, core=core, old_fragment=old, new_fragment=replacement,
                       edit_rank=rank, dev_support=support, similarity=similarity)
            if canonical not in proposals or (rank, core) < (proposals[canonical]["edit_rank"], proposals[canonical]["core"]):
                proposals[canonical] = row
    return sorted(proposals.values(), key=lambda r: (r["edit_rank"], -r["similarity"], r["child_smiles"]))


def generate(seed_path, edits_path, output):
    with edits_path.open() as f:
        rules = defaultdict(list)
        for row in csv.DictReader(f):
            rules[row["old_fragment"]].append(
                (int(row["rank"]), row["new_fragment"], int(row["support"])))
    count = 0
    with seed_path.open() as seeds, output.with_suffix(".partial").open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        for parent in csv.DictReader(seeds):
            for i, r in enumerate(propose(parent, rules), 1):
                w.writerow(dict(r, proposal_rank=i))
                count += 1
    output.with_suffix(".partial").replace(output)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (seed_path, edits_path, output)}
    output.with_name("proposal_seal.json").write_text(
        json.dumps(dict(proposals=count, sha256=hashes), indent=2)+"\n")
    print("Sealed", count, "directional proposals", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for argument in ("seeds", "edits", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    generate(args.seeds, args.edits, args.output)
