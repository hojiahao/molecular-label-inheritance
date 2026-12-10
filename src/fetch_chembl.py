"""Download the ChEMBL 37 single-assay snapshot or verify the locally archived input."""

import csv
import hashlib
import io
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = "https://www.ebi.ac.uk/chembl/api/data/"
FIELDS = [
    "activity_id",
    "canonical_smiles",
    "molecule_chembl_id",
    "standard_type",
    "standard_relation",
    "standard_value",
    "standard_units",
    "potential_duplicate",
    "data_validity_comment",
    "activity_comment",
]
ASSAY = "CHEMBL3301364"


def get(url):
    with urllib.request.urlopen(url, timeout=50) as response:
        return json.load(response)


def download_page(offset):
    query = urllib.parse.urlencode(
        {
            "assay_chembl_id": ASSAY,
            "order_by": "activity_id",
            "limit": 200,
            "offset": offset,
            "only": ",".join(FIELDS),
        }
    )
    return get(BASE + "activity.json?" + query)


def main():
    path = RAW / (ASSAY + ".csv")
    meta_path = ROOT / "data" / "chembl_manifest.json"
    if path.exists() and meta_path.exists():
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == json.loads(meta_path.read_text())["sha256"]
        )
        return
    version = get(BASE + "status.json")["chembl_db_version"]
    if version != "ChEMBL_37":
        raise RuntimeError("Use the archived ChEMBL 37 snapshot")
    assay = get(BASE + "assay/" + ASSAY + ".json")
    first = download_page(0)
    count = first["page_meta"]["total_count"]
    pages = [first]
    with ThreadPoolExecutor(max_workers=4) as pool:
        pages.extend(pool.map(download_page, range(200, count, 200)))
    rows = [r for p in pages for r in p["activities"]]
    assert len(rows) == len({r["activity_id"] for r in rows}) == count
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue().encode()
    path.write_bytes(data)
    meta = dict(
        version=version,
        source=BASE + "assay/" + ASSAY + ".json",
        assay=assay,
        fields=FIELDS,
        rows=count,
        sha256=hashlib.sha256(data).hexdigest(),
    )
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print("Downloaded ChEMBL", count, flush=True)


if __name__ == "__main__":
    main()
