"""Scan linked CIDs in the PubChem Compound 'Solubility' annotation index.

Archive hashes and matched source identifiers. Source text is fetched on demand
by identifier because third-party annotations have distinct reuse terms.
"""
import concurrent.futures
import csv
import hashlib
import json
import time
import urllib.request
from collections import Counter

from remeasure_public_match import frozen_pairs, OUT, ROOT, read_csv, write_csv

URL = 'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/annotations/heading/JSON?heading=Solubility&page='
def scan(page, wanted):
    url = URL + str(page)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=40) as response:
                data = response.read()
            info = json.loads(data)['Annotations']
            break
        except (OSError, ValueError):
            if attempt == 3: raise
            time.sleep(2 ** (attempt + 1))
    rows = []
    for row in info['Annotation']:
        hits = wanted.intersection(row.get('LinkedRecords',{}).get('CID',[]))
        for cid in sorted(hits):
            rows.append(dict(cid=cid, anid=row['ANID'], depositor=row['SourceName'], source_id=row.get('SourceID'), source_url=row.get('URL'), source_license=row.get('LicenseURL'),page=page))
    return dict(page=page, total_pages=info['TotalPages'], rows=len(info['Annotation']), sha256=hashlib.sha256(data).hexdigest(), hits=rows)

def main():
    pairs, targets = frozen_pairs()
    bycid = {}
    for r in read_csv(ROOT/'outputs/source_extension/endpoints.csv'):
        if r['identity'] in targets and r['cid']:
            bycid[int(r['cid'])] = r['identity']
    assert len(bycid) == len(targets)
    cache = OUT/'annotations_pages'
    cache.mkdir(exist_ok=True)
    def load_or_scan(page):
        dest = cache/f'{page:03}.json'
        if dest.exists(): return json.loads(dest.read_text())
        result=scan(page, set(bycid))
        temp = dest.with_suffix('.part')
        temp.write_text(json.dumps(result,ensure_ascii=False,sort_keys=True)+'\n')
        temp.replace(dest)
        return result
    count=load_or_scan(1)['total_pages']
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        pages=list(pool.map(load_or_scan,range(1,count+1)))
    if any(page['total_pages'] != count for page in pages):
        raise ValueError('PubChem pagination changed during the audit')
    hits = [dict(hit,endpoint=bycid[hit['cid']]) for page in pages for hit in page['hits']]
    write_csv(OUT/'annotations_cid_hits.csv',['cid','anid','depositor','source_id','source_url','source_license','page','endpoint'],hits)
    mirrors = [h for h in hits if '/bioassay/1996' in str(h.get('source_url','')).lower()]
    distinct = [h for h in hits if '/bioassay/1996' not in str(h.get('source_url','')).lower()]
    keys = {hit['endpoint'] for hit in hits}
    remaining = {hit['endpoint'] for hit in distinct}
    candidate = [dict(parent=a,child=b,arm=arm) for a,b,arm in pairs if a in remaining and b in remaining]
    write_csv(OUT/'annotations_candidate_pairs.csv',['parent','child','arm'],candidate)
    write_csv(OUT/'annotations_nonmirror_hits.csv',['cid','anid','depositor','source_id','source_url','source_license','page','endpoint'],distinct)
    result = dict(query=URL+'1',pages=count,annotation_records=sum(page['rows'] for page in pages),
                  target_cids=len(bycid),hit_records=len(hits),target_cids_with_any_annotation=len(keys),
                  pairs_with_both_endpoints_including_mirror=sum(a in keys and b in keys for a,b,_ in pairs),
                  original_assay_mirror_rows=len(mirrors),remaining_candidate_rows=len(distinct),
                  remaining_distinct_cids=len(remaining),candidate_pairs_after_mirror_exclusion=len(candidate),
                  distinct_contributing_sources=Counter(h['depositor'] for h in hits))
    (OUT/'annotations_summary.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    main()
