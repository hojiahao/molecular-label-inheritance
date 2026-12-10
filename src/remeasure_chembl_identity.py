"""Search ChEMBL solubility activities by exact target identities in addition to assay-description searches."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor

from remeasure_chembl_fetch import CHEMBL, FIELDS, RAW, ROOT, download


def batched(values, n):
    return [(i//n, values[i:i+n]) for i in range(0, len(values), n)]


def query_molecule(group):
    idx, keys = group
    snap = download(f"keyquery_{idx:03}.json", CHEMBL+"molecule.json",
                    {"molecule_structures__standard_inchi_key__in": ",".join(keys), "only": "molecule_chembl_id",
                     "limit": 1000, "order_by": "molecule_chembl_id"})
    page = json.loads(snap.read_text())
    assert len(page["molecules"]) == page["page_meta"]["total_count"]
    return [row["molecule_chembl_id"] for row in page["molecules"]]


def query_activities(group):
    idx, ids = group
    records = []
    for offset in range(0, 100000, 1000):
        snap = download(f"solub_{idx:03}_{offset:05}.json", CHEMBL+"activity.json",
                        {"molecule_chembl_id__in": ",".join(ids), "standard_type__in": "Solubility,solubility,Log S,LogS,logS,Kinetic_solubility,log(Kinetic_solubility),-log(solubility),Kinetic_solubility(app),Aqueous solubility,Log solubility",
                         "only": FIELDS, "order_by": "activity_id", "limit": 1000, "offset": offset})
        page = json.loads(snap.read_text())
        records.extend(page["activities"])
        if not page["page_meta"]["next"]:
            assert len(records) == page["page_meta"]["total_count"]
            return records
    raise RuntimeError("Excess query page count")


if __name__ == "__main__":
    with (ROOT/"outputs/disagreement_followup/frame.csv").open() as infile:
        keys = sorted({row[side+"_full_inchikey"] for row in csv.DictReader(infile)
                       if row["status_strict"] == "unresolved" for side in ("parent", "child")})
    assert len(keys) == 4836
    (RAW/"query_keys.txt").write_text("\n".join(keys)+"\n")
    download("chembl_release.json", CHEMBL+"status.json")
    with ThreadPoolExecutor(4) as pool:
        groups = pool.map(query_molecule, batched(keys, 85))
        ids = sorted({item for group in groups for item in group})
        print(len(ids), "ChEMBL molecule identifiers", flush=True)
        rows = [row for group in pool.map(query_activities, batched(ids, 85)) for row in group]
    print(len(rows), "solubility activity rows", flush=True)
    assays = sorted({row["assay_chembl_id"] for row in rows})
    for i, group in batched(assays, 100):
        snap = download(f"identity_assays_{i:03}.json", CHEMBL+"assay.json", {"assay_chembl_id__in": ",".join(
            group), "limit": 1000, "only": "assay_chembl_id,description,document_chembl_id,src_id"})
        assert {r["assay_chembl_id"] for r in json.loads(snap.read_text())["assays"]} == set(group)
