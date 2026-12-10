"""Fetch the PubChem AID 1996 depositor record and all substance rows from PUG REST."""
import csv
import hashlib
import io
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/1996"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/raw/pubchem1996"
MANIFEST = DEST / "manifest.json"
RAW_NAME = "AID1996.csv"
PINNED = {
    "description.json": "5e58708185f22925af6e4bfe8a6dc6efb65bb579985a88caa6cbf0bcb8dccc2e",
    "sids.json": "659533a80e58c2e8dfb98eac9e6853019a9fe0c83b8449ab8528011dabdcc735",
    RAW_NAME: "caa7104407229f5a98b8dbf6b188fb67a443a5e46f95ee46545dcbb31f49e9bb",
}


def get(url):
    for attempt in range(6):
        try:
            with urlopen(url, timeout=70) as response:
                return response.read()
        except OSError:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch():
    DEST.mkdir(exist_ok=True, parents=True)
    if MANIFEST.exists() and all((DEST / name).is_file() for name in PINNED):
        manifest = json.loads(MANIFEST.read_text())
        if manifest["sha256"] != PINNED:
            raise RuntimeError("The manifest no longer matches the frozen assay snapshot")
        for name, expected in PINNED.items():
            if digest(DEST / name) != expected:
                raise RuntimeError(f"Snapshot hash mismatch for {name}")
        print(f"Verified {manifest['substances']} raw substance records")
        return
    with tempfile.TemporaryDirectory(dir=DEST) as work:
        stage = Path(work)
        for name, suffix in [("description.json", "/description/JSON"), ("sids.json", "/sids/JSON")]:
            (stage / name).write_bytes(get(BASE + suffix))
        sids = json.loads((stage / "sids.json").read_bytes()
                          )["InformationList"]["Information"][0]["SID"]

        def batch(start):
            # Keep within URL length limit, avoid burdening the public service.
            request_sids = sids[start:start + 500]
            query = "?sid=" + ",".join(map(str, request_sids))
            data = get(BASE + "/CSV" + query)
            reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
            rows = list(reader)
            observed = [int(r["PUBCHEM_SID"]) for r in rows if r["PUBCHEM_RESULT_TAG"].isdigit()]
            if len(observed) != len(set(observed)) or set(observed) != set(request_sids):
                raise ValueError(f"SID discrepancy in batch {start}")
            return reader.fieldnames, rows

        collected = []
        metadata = None
        fields = None
        with ThreadPoolExecutor(max_workers=3) as pool:
            for fieldnames, rows in pool.map(batch, range(0, len(sids), 500)):
                if fields is None:
                    fields = fieldnames
                    metadata = [r for r in rows if not r["PUBCHEM_RESULT_TAG"].isdigit()]
                if fieldnames != fields:
                    raise ValueError("Assay schema changed during download")
                collected.extend(r for r in rows if r["PUBCHEM_RESULT_TAG"].isdigit())
        collected.sort(key=lambda r: int(r["PUBCHEM_RESULT_TAG"]))
        if len(collected) != len(set(sids)):
            raise ValueError("Missing or duplicated raw SID")
        with (stage / RAW_NAME).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(metadata)
            writer.writerows(collected)
        hashes = {name: digest(stage / name)
                  for name in ["description.json", "sids.json", RAW_NAME]}
        if hashes != PINNED:
            raise RuntimeError("PubChem response differs from the frozen assay snapshot")
        manifest = dict(aid=1996, source=BASE, processed="Unchanged field values; metadata rows retained once, result tags sorted numerically, LF newlines",
                        substances=len(collected), sha256=hashes)
        for name in hashes:
            (stage / name).replace(DEST / name)
        (stage / MANIFEST.name).write_text(json.dumps(manifest, indent=2) + "\n")
        (stage / MANIFEST.name).replace(MANIFEST)
        print(f"Fetched {len(collected)} substance rows", flush=True)


if __name__ == "__main__":
    fetch()
