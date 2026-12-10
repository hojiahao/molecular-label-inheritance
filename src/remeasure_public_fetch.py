"""Archive candidate external measurement panels. Reuses snapshots on reruns."""
import concurrent.futures
import gzip
import hashlib
import json
import time
import urllib.request
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/remeasure_public"
DV = "https://entrepot.recherche.data.gouv.fr/api/"
PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid"
# All deposited AIDs from the frozen Entrez assay-name search except the original
# AID1996, plus the three ChEMBL accessions discussed by the primary source.
AIDS = (1615, 367335, 463237, 504590, 504595, 504606, 504780, 517483,
        602237, 602287, 602443, 602457, 602458, 602480, 606574, 624112,
        624130, 624321, 624323, 624462, 1645848)
STRAS = ("cne1", "cne2", "lc", "pict", "prest", "boehringer")
META = DV + "datasets/:persistentId/?persistentId=doi:10.57745/ZWS0WC"
def retrieve(job):
    name, url, upstream_md5 = job
    p = RAW / name
    if p.exists():
        b = gzip.decompress(p.read_bytes()) if name.endswith(".gz") else p.read_bytes()
    else:
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "academic-solubility-coverage/1.0"})
                with urllib.request.urlopen(req, timeout=70) as response:
                    b = response.read()
                if not b or b.lstrip().lower().startswith(b"<html"):
                    raise ValueError("Unexpected source payload")
                break
            except (OSError, ValueError):
                if attempt == 5: raise
                time.sleep(2 ** attempt)
        if upstream_md5 and hashlib.md5(b).hexdigest() != upstream_md5:
            raise ValueError(f'Publisher checksum mismatch {name}')
        part = p.with_suffix(".tmp")
        part.write_bytes(gzip.compress(b, mtime=0) if name.endswith(".gz") else b)
        part.replace(p)
    return dict(file=name, url=url, raw_bytes=len(b), raw_sha256=hashlib.sha256(b).hexdigest(), publisher_md5=upstream_md5)
def main():
    RAW.mkdir(exist_ok=True, parents=True)
    manifest = [retrieve(("strasbourg_metadata.json", META, None))]
    files = json.loads((RAW/"strasbourg_metadata.json").read_text())['data']['latestVersion']['files']
    jobs = []
    for entry in files:
        f=entry['dataFile']
        name=f['filename']
        if name=="README.TXT" or any(name.startswith(s + "_") for s in STRAS):
            jobs.append(('strasbourg_'+name+('.gz' if name.endswith('.sdf') else ''),DV+'access/datafile/'+str(f['id']),f['checksum']['value']))
    filename = "41598_2026_74876_MOESM2_ESM.xlsx"
    jobs.append(("ncats_tox21_solubility_supplement.xlsx",
                 "https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-026-74876-8/MediaObjects/"+filename,None))
    for lower in ("all",10,100):
        term = f'solubility[ANAM] AND {lower}:99999999[TSC] NOT ChEMBL[SNME] NOT "BindingDB"[SNME]'
        if lower == "all":
            term = 'solubility[ANAM] NOT ChEMBL[SNME] NOT "BindingDB"[SNME]'
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urllib.parse.urlencode(
            dict(db="pcassay",term=term,retmax=1000,retmode="json"))
        jobs.append((f"pubchem_name_search_{lower}.json",url,None))
    for aid in AIDS:
        jobs.append((f'aid{aid}_description.json',f'{PUG}/{aid}/description/JSON',None))
        jobs.append((f'aid{aid}_rows.csv.gz',f'{PUG}/{aid}/CSV',None))
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        results={ex.submit(retrieve,j):j for j in jobs}
        for fut in concurrent.futures.as_completed(results):
            j=results[fut]
            try:
                manifest.append(fut.result())
                print(j[0],flush=True)
            except Exception as err:
                manifest.append(dict(file=j[0],url=j[1],error=str(err)))
    (RAW/'retrieved_manifest.json').write_text(json.dumps(sorted(manifest,key=lambda x:x['file']),indent=2)+'\n')
    with (RAW / "manifest.json").open() as stream:
        expected = {row["file"]: row["raw_sha256"] for row in json.load(stream)}
    observed = {row["file"]: row.get("raw_sha256") for row in manifest}
    mismatches = sorted(name for name in expected.keys() | observed.keys()
                        if not observed.get(name) or observed[name] != expected.get(name))
    if mismatches:
        raise RuntimeError("Downloads differ from the published snapshot: " + ", ".join(mismatches))

if __name__ == '__main__':
    main()
