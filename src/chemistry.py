"""Enumerate measured, single-cut matched pairs inside preassigned groups."""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.warning")
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
ELEMENTS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}


@lru_cache(None)
def structure(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol or not mol.GetNumHeavyAtoms():
        return None
    key = Chem.MolToInchiKey(mol).split("-")[0]
    canonical = Chem.MolToSmiles(mol)
    organic = (
        "." not in canonical
        and any(a.GetAtomicNum() == 6 for a in mol.GetAtoms())
        and all(a.GetAtomicNum() in ELEMENTS for a in mol.GetAtoms())
    )
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if organic else ""
    return key, canonical, scaffold, Descriptors.MolWt(mol)


@lru_cache(None)
def cuts(canonical):
    mol = Chem.MolFromSmiles(canonical)
    total = mol.GetNumHeavyAtoms()
    descriptions = set()
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        split = Chem.FragmentOnBonds(mol, [bond.GetIdx()], dummyLabels=[(0, 0)])
        pieces = Chem.GetMolFrags(split, asMols=True)
        core, side = sorted(pieces, key=lambda m: m.GetNumHeavyAtoms(), reverse=True)
        count = core.GetNumHeavyAtoms()
        if 3 * count < 2 * total or side.GetNumHeavyAtoms() > 8:
            continue
        dummy = next(a for a in core.GetAtoms() if a.GetAtomicNum() == 0)
        capped = Chem.RWMol(core)
        capped.ReplaceAtom(dummy.GetIdx(), Chem.Atom(1))
        capped = Chem.RemoveHs(capped)
        descriptions.add(
            (Chem.MolToSmiles(core), Chem.MolToSmiles(side), count, Chem.MolToSmiles(capped))
        )
    return sorted(descriptions)


@lru_cache(None)
def fingerprint(smi):
    return MORGAN.GetFingerprint(Chem.MolFromSmiles(smi))


def matched_pairs(molecules):
    """Input maps nonoverlapping connectivity IDs to (isomeric SMILES, Murcko)."""
    groups = defaultdict(list)
    for key, (smi, scaffold) in molecules.items():
        groups[scaffold].append((key, smi))
    pairs = {}
    for scaffold, entries in groups.items():
        if not scaffold or len(entries) < 2:
            continue
        by_smiles = {smi: key for key, smi in entries}
        at_site = defaultdict(set)
        core_sizes = {}
        for key, smi in entries:
            for core, side, n, capped in cuts(smi):
                core_sizes[core] = n
                at_site[core].add((key, side))
                if capped in by_smiles:
                    at_site[core].add((by_smiles[capped], "H"))
        for core, variants in at_site.items():
            for (left, lvar), (right, rvar) in combinations(sorted(variants), 2):
                if left == right or lvar == rvar:
                    continue
                tag = (-core_sizes[core], core, lvar, rvar)
                if (left, right) not in pairs or tag < pairs[left, right]:
                    pairs[left, right] = tag
    for (left, right), (_, core, lvar, rvar) in sorted(pairs.items()):
        sl, sr = molecules[left][0], molecules[right][0]
        similarity = DataStructs.TanimotoSimilarity(fingerprint(sl), fingerprint(sr))
        yield left, right, similarity, molecules[left][1], core, lvar, rvar
