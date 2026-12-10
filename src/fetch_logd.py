"""Fetch or verify the AstraZeneca pH 7.4 logD assay and its source metadata."""
import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from fetch_chembl import BASE, FIELDS

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/raw/logd"
ASSAY = "CHEMBL3301363"
DOCUMENT = "CHEMBL3301361"
META = DEST / "manifest.json"
LIPO_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv"
LIPO_SHA = "aed41590cb30609d51d8e08ad3ff06495a76e80e211358801f596b10da69bacd"


def get(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    DEST.mkdir(exist_ok=True)
    benchmark = DEST / "Lipophilicity.csv"
    if not benchmark.exists():
        content = get(LIPO_URL)
        assert digest(content) == LIPO_SHA
        benchmark.write_bytes(content)
    assert digest(benchmark.read_bytes()) == LIPO_SHA
    if META.exists():
        for name, expected in json.loads(META.read_text())["sha256"].items():
            assert digest((DEST / name).read_bytes()) == expected, name
        return
    sources = {"assay.json": BASE + "assay/" + ASSAY + ".json",
               "document.json": BASE + "document/" + DOCUMENT + ".json",
               "status.json": BASE + "status.json"}
    with ThreadPoolExecutor(3) as pool:
        blobs = dict(zip(sources, pool.map(get, sources.values())))
    if json.loads(blobs["status.json"])["chembl_db_version"] != "ChEMBL_37":
        raise RuntimeError("The fixed snapshot uses ChEMBL 37. Restore data/raw/logd from the archive.")
    assert json.loads(blobs["assay.json"])["document_chembl_id"] == DOCUMENT

    def page(offset):
        query = urlencode(dict(assay_chembl_id=ASSAY, order_by="activity_id", limit=500,
                               offset=offset, only=",".join(FIELDS)))
        return json.loads(get(BASE + "activity.json?" + query))
    first = page(0)
    count = first["page_meta"]["total_count"]
    with ThreadPoolExecutor(4) as pool:
        pages = [first, *pool.map(page, range(500, count, 500))]
    rows = [r for p in pages for r in p["activities"]]
    assert len(rows) == len({r["activity_id"] for r in rows}) == count
    assert [r["activity_id"] for r in rows] == sorted(r["activity_id"] for r in rows)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    blobs["activities.csv"] = buf.getvalue().encode()
    for name, data in blobs.items():
        (DEST / name).write_bytes(data)
    manifest = dict(database=json.loads(blobs["status.json"])["chembl_db_version"],
                    assay=ASSAY, document=DOCUMENT, doi="10.6019/CHEMBL3301361",
                    fields=FIELDS, rows=count, metadata_urls=sources,
                    activity_query=BASE + "activity.json?assay_chembl_id=" + ASSAY,
                    benchmark_url=LIPO_URL, benchmark_sha256=LIPO_SHA, license="ChEMBL CC BY-SA 3.0", license_url="https://creativecommons.org/licenses/by-sa/3.0/",
                    sha256={name: digest(data) for name, data in blobs.items()})
    META.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print("Archived", count, "rows in", manifest["database"])


if __name__ == "__main__":
    main()
