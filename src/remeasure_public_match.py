"""Match frozen unresolved pair endpoints to independent measurement deposits."""
import csv
import gzip
import json
import zipfile
from xml.etree import ElementTree as ET
from collections import Counter
from pathlib import Path
from rdkit import Chem, RDLogger
from remeasure_public_fetch import AIDS, RAW, ROOT, STRAS

RDLogger.DisableLog("rdApp.*")
OUT = ROOT / 'outputs/remeasure_public'
OUT.mkdir(exist_ok=True)
def read_csv(path):
    with open(path, newline='') as stream:
        return list(csv.DictReader(stream))

def write_csv(path, fields, rows):
    with path.open('w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)

def canonical(m):
    return Chem.MolToSmiles(m, isomericSmiles=True)

def frozen_pairs():
    final = {(r['parent'],r['child']):r['strict'] for r in read_csv(ROOT/'outputs/integrity_audit/boundary_pairs.csv')}
    pairs = [(r['parent'],r['child'],'history' if r['transform_history']=='1' else 'similarity')
             for r in read_csv(ROOT/'outputs/source_ranking/censored_selection.csv')
             if r['similarity'] != r['transform_history'] and
             final.get((r['parent'],r['child']),r['outcome']) == 'unresolved']
    keys = {k for row in pairs for k in row[:2]}
    target = {r['identity']:canonical(Chem.MolFromSmiles(r['smiles'])) for r in read_csv(ROOT/'outputs/source_extension/endpoints.csv') if r['identity'] in keys}
    assert len(target) == len(keys)
    return pairs, target

def pubchem(aid):
    with gzip.open(RAW/f'aid{aid}_rows.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if not r['PUBCHEM_RESULT_TAG'].isdigit():
                continue
            yield r['PUBCHEM_SID'], Chem.MolFromSmiles(r['PUBCHEM_EXT_DATASOURCE_SMILES']), r

def ncats_supplement():
    """Load only the solubility table and ignore all predicted columns."""
    ns = {'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(RAW/'ncats_tox21_solubility_supplement.xlsx') as archive:
        strings = [''.join(e.itertext()) for e in ET.fromstring(archive.read('xl/sharedStrings.xml'))]
        sheet = ET.fromstring(archive.read('xl/worksheets/sheet2.xml'))
        for row in sheet.findall('s:sheetData/s:row',ns):
            vals = {}
            for cell in row:
                v=cell.find('s:v',ns)
                if v is not None:
                    column = cell.get('r').rstrip('0123456789')
                    vals[column]=strings[int(v.text)] if cell.get('t')=='s' else v.text
            if vals.get('B') in ('0','1') and vals.get('A'):
                yield row.get('r'), Chem.MolFromSmiles(vals['A']), dict(solubility_class=vals['B'])

def strasbourg(source, status):
    with gzip.open(RAW/f'strasbourg_{source}_{status}.sdf.gz','rb') as f:
        for pos, mol in enumerate(Chem.ForwardSDMolSupplier(f,strictParsing=False), 1):
            if mol is None:
                yield str(pos), None, {}
                continue
            record = {k:mol.GetProp(k) for k in mol.GetPropNames()}
            yield record.get('ID', str(pos)), mol, record

def main():
    target_pairs, targets = frozen_pairs()
    pub = [(f'AID_{aid}', 'deposited', pubchem(aid)) for aid in AIDS]
    pub.append(('NCATS_TOX21_2026','deposited',ncats_supplement()))
    strat = [(f'Strasbourg_{source}', kind, strasbourg(source,kind))
             for source in STRAS for kind in ('curated','discarded')]
    matches = []
    summaries = []
    pair_hits = []
    inverse = {s:k for k,s in targets.items()}
    for source, stratum, records in pub+strat:
        n = 0
        n_valid = 0
        primary, loose, exact = set(), set(), set()
        for id_, m, attributes in records:
            n += 1
            if m is None: continue
            n_valid += 1
            full = Chem.MolToInchiKey(m)
            if not full: continue
            key = full.split('-')[0]
            if key not in targets: continue
            loose.add(key)
            smi = canonical(m)
            recorded_match = smi in inverse and key == inverse[smi]
            if recorded_match:
                exact.add(key)
            # Require a fully specified single-component, electrically neutral formulation.
            primary_id = (recorded_match and '.' not in smi and Chem.GetFormalCharge(m)==0 and
                          not any(str(x.specified)=='Unspecified' for x in Chem.FindPotentialStereo(m)))
            if primary_id:
                primary.add(key)
            matches.append(dict(source=source,stratum=stratum,record=id_,connectivity=key,full_inchikey=full,recorded_structure_equal=int(recorded_match),strict_identity=int(primary_id),source_form=smi,structure_record=json.dumps(attributes,ensure_ascii=False,sort_keys=True)))
        for a,b,arm in target_pairs:
            if a in exact and b in exact:
                pair_hits.append(dict(source=source,stratum=stratum,parent=a,child=b,arm=arm,both_strict=int(a in primary and b in primary)))
        summaries.append(dict(source=source,stratum=stratum,source_rows=n,valid_structures=n_valid,any_connectivity=len(loose),exact_recorded_structure=len(exact),strict_identity=len(primary),pairs_any_connectivity=sum(a in loose and b in loose for a,b,_ in target_pairs),pairs_both_recorded_exact=sum(a in exact and b in exact for a,b,_ in target_pairs),pairs_both_strict=sum(a in primary and b in primary for a,b,_ in target_pairs)))
    unions = []
    for source in sorted({r['source'] for r in matches}):
        from_source = [r for r in matches if r['source']==source]
        loose = {r['connectivity'] for r in from_source}
        exact = {r['connectivity'] for r in from_source if r['recorded_structure_equal']}
        strict = {r['connectivity'] for r in from_source if r['strict_identity']}
        unions.append(dict(source=source,distinct_connectivity=len(loose),distinct_exact=len(exact),distinct_strict=len(strict),
                           pairs_any_connectivity=sum(a in loose and b in loose for a,b,_ in target_pairs),
                           pairs_exact=sum(a in exact and b in exact for a,b,_ in target_pairs),
                           pairs_strict=sum(a in strict and b in strict for a,b,_ in target_pairs)))
    write_csv(OUT/'with_discarded_union.csv',list(unions[0]),unions)
    write_csv(OUT/'coverage.csv',list(summaries[0]),summaries)
    write_csv(OUT/'endpoint_hits.csv',['source','stratum','record','connectivity','full_inchikey','recorded_structure_equal','strict_identity','source_form','structure_record'],matches)
    write_csv(OUT/'complete_pair_hits.csv',['source','stratum','parent','child','arm','both_strict'],pair_hits)
    (OUT/'target_frame.json').write_text(json.dumps(dict(n_pairs=len(target_pairs),unique_targets=len(targets),arms=Counter(r[2] for r in target_pairs)),indent=2)+'\n')
    print((OUT/'target_frame.json').read_text(), (OUT/'coverage.csv').read_text())
if __name__=='__main__':
    main()
