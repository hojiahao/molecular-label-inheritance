"""Fetch immutable public sources and verify repository blob IDs or release MD5."""

import base64
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
COMMIT = "8e02b548fd9a78778ff89a5aa9a460d1a289cc3a"
BLOBS = [
    "bee0914cf2b24bf2e02ebdba536ef56b7fc9fccf",
    "3372af0fa2f6a25c650ef86978176b98580066d4",
    "74baaacd3f618f9094f6dc90dc1a78109b924ebe",
    "5fec51479f24e91c9ce5625c50a0d17fa6d37b47",
    "20a02e8fcdd4707a3ece04c2301dd5b5c9c40c69",
    "da159a3d1c976c77f0391b2789d479ec1bb3d43a",
    "681a0d1a73e38bf70ea4db1e010386563faa626e",
    "09f8b40078032698366d01280aebd9116040c0fc",
    "768e5941953ca79fc00317814620933b3cd2070b",
]
RELEASE = {
    "BigSolDBv2.2.csv": "a1e12ae9575319ac4f89fea6a63a6422",
    "BigSolDBv2.2_methods.csv": "4e7a688055d0e8ebf4c8c3a202b29b7c",
    "BigSolDBv2.2_solid_forms.csv": "3a077abad5373f52341f7915a9a38757",
}


def fetch(entry):
    name, url, checksum, kind = entry
    path = RAW / name
    for attempt in range(4):
        try:
            if path.exists():
                data = path.read_bytes()
            else:
                headers = {
                    "User-Agent": "academic-solubility-audit/1.0",
                    "Accept": "application/vnd.github.raw+json",
                }
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=60) as response:
                    data = response.read()
                if kind == "git_sha1" and data.startswith(b"{"):
                    data = base64.b64decode(json.loads(data)["content"])
            actual = (
                hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                if kind == "git_sha1"
                else hashlib.md5(data).hexdigest()
            )
            if actual != checksum:
                raise ValueError(f"Checksum mismatch: {name} ({actual})")
            if not path.exists():
                path.write_bytes(data)
            return {
                "name": name,
                "url": url,
                kind: actual,
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
        except (OSError, ValueError, KeyError):
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    entries = []
    for letter, sha in zip("ABCDEFGHI", BLOBS):
        name = f"dataset-{letter}.csv"
        url = f"https://api.github.com/repos/mcsorkun/AqSolDB/git/blobs/{sha}"
        entries.append((name, url, sha, "git_sha1"))
    bio_sha = "a1fc97b07b02b22c4255d0d8c5a8efec878e8015"
    entries.append(
        (
            "ADME_public_set_3521.csv",
            "https://api.github.com/repos/molecularinformatics/Computational-ADME/git/blobs/"
            + bio_sha,
            bio_sha,
            "git_sha1",
        )
    )
    for name, md5 in RELEASE.items():
        entries.append(
            (name, f"https://zenodo.org/records/22648301/files/{name}?download=1", md5, "md5")
        )
    with ThreadPoolExecutor(max_workers=4) as pool:
        manifest = list(pool.map(fetch, entries))
    (ROOT / "data" / "manifest.json").write_text(
        json.dumps({"aqsoldb_commit": COMMIT, "files": manifest}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
