"""Snapshot the reported kinetic-solubility ChEMBL assay/activity search and the public LogSkin/LogSapp compilation."""
import argparse
import concurrent.futures
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/remeasure_chembl"
CHEMBL = "https://www.ebi.ac.uk/chembl/api/data/"
ARCHIVE = "https://entrepot.recherche.data.gouv.fr/api/"
FIELDS = "activity_id,assay_chembl_id,canonical_smiles,molecule_chembl_id,standard_type,standard_relation,standard_value,standard_units,activity_comment,data_validity_comment,record_id,document_chembl_id"


def download(name, url, params=None):
    dest = RAW / name
    if dest.is_file():
        return dest
    for attempt in range(4):
        try:
            resp = requests.get(url, params=params, timeout=(15, 130))
            resp.raise_for_status()
            if name.endswith(".json"):
                resp.json()
            elif name.endswith(".tab") and b"\t" not in resp.content.splitlines()[0]:
                raise ValueError(f"Expected a tabular download of {name}")
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(resp.content)
            tmp.replace(dest)
            return dest
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def snapshot_assays():
    offset = 0
    assays = []
    while True:
        params = {"description__icontains": "kinetic solubility", "limit": 500, "offset": offset,
                  "only": "assay_chembl_id,description,document_chembl_id,src_id", "order_by": "assay_chembl_id"}
        snapshot = download(f"assay_ordered_{offset:04}.json", CHEMBL + "assay.json", params)
        page = json.loads(snapshot.read_text())
        assays.extend(page["assays"])
        if not page["page_meta"]["next"]:
            break
        offset += 500
    assert len(assays) == len({a["assay_chembl_id"] for a in assays}) == page["page_meta"]["total_count"]
    return sorted(a["assay_chembl_id"] for a in assays)


def activity_group(group):
    n, assay_ids = group
    offset = 0
    count = 0
    seen = set()
    while True:
        params = {"assay_chembl_id__in": ",".join(assay_ids), "only": FIELDS,
                  "limit": 1000, "offset": offset, "order_by": "activity_id"}
        snap = download(f"activities_{n:03}_{offset:05}.json", CHEMBL + "activity.json", params)
        page = json.loads(snap.read_text())
        for row in page["activities"]:
            assert row["assay_chembl_id"] in assay_ids
            assert row["activity_id"] not in seen
            seen.add(row["activity_id"])
        count += len(page["activities"])
        if not page["page_meta"]["next"]:
            break
        offset += 1000
    assert count == page["page_meta"]["total_count"]
    return count


def download_compilation():
    meta = download("industrial.json", ARCHIVE + "datasets/:persistentId/",
                    {"persistentId": "doi:10.57745/ANHVUS"})
    download("kinetic_provenance_pubmed.json", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
             {"db": "pubmed", "id": "21640593,21214224,30216722,30067358", "retmode": "json"})
    files = {f["label"]: f["dataFile"]
             for f in json.loads(meta.read_text())["data"]["latestVersion"]["files"]}
    for label, archive_name in [("README.txt", "industrial_readme.txt"),
                                ("LogSapp.tab", "apparent.tab"), ("LogSkin.tab", "kinetic.tab")]:
        datafile = files[label]
        dest = download(archive_name, ARCHIVE + "access/datafile/" + str(datafile["id"]))
        if label == "README.txt":
            assert dest.stat().st_size == datafile["filesize"]
        else:
            # Dataverse regenerates tabular exports, so byte lengths differ from stored tab metadata.
            import csv
            with dest.open(newline="") as infile:
                count = sum(1 for _ in csv.DictReader(infile, delimiter="\t"))
            expected_rows = {"LogSapp.tab": 5012, "LogSkin.tab": 43397}
            assert count == expected_rows[label]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=("chembl", "compilation"))
    source = parser.parse_args().source
    RAW.mkdir(parents=True, exist_ok=True)
    if source == "compilation":
        download_compilation()
    else:
        assay_ids = snapshot_assays()
        groups = [(i // 35, assay_ids[i:i+35]) for i in range(0, len(assay_ids), 35)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            counts = list(executor.map(activity_group, groups))
        print(f"Complete: {len(assay_ids)} assays, {sum(counts)} activity rows")
