import hashlib
import json
import requests
from pathlib import Path
from xml.etree import ElementTree as ET
raw = Path(__file__).resolve().parents[1]/'data/raw/remeasure_chembl'
base = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi'


def article(pmc):
    res = requests.get(base, params={'db': 'pmc', 'id': pmc, 'retmode': 'xml'}, timeout=45)
    res.raise_for_status()
    return ET.fromstring(res.content), hashlib.sha256(res.content).hexdigest(), res.url


def txt(el):
    return ' '.join(''.join(el.itertext()).split())


root, digest, source = article('7769008')
tbl = next(t for t in root.findall('.//table-wrap') if t.findtext('label') == 'Table 2.')
marker = {'21', '24', '25', '28'}
table = {txt(row[0]): txt(row[-1]) for row in tbl.findall('.//tbody/tr') if txt(row[0]) in marker}
assert table == {'21': '21.3', '24': '4.2', '25': '8.0', '28': '31.2'}
method = next(e for e in root.findall('.//p')
              if 'Aqueous solubility was determined by a published procedure' in txt(e))
assert any(ref.get('rid') == 'R48' for ref in method.findall('.//xref'))
ref = next(r for r in root.findall('.//ref') if r.get('id') == 'R48')
assert '10.1016/j.bmc.2019.05.037' in txt(ref)
root2, digest2, source2 = article('8274818')
method2 = next(t for t in root2.findall('.//p')
               if 'samples were incubated at room temperature for 6 hours' in txt(t).lower())
methodtext = txt(method2)
assert 'ph 7.4' in methodtext.lower() and '150' in methodtext
meta = {'document': 'CHEMBL4673282', 'source': source, 'full_article_sha256': digest, 'table_id': 'Table 2', 'table2_compound_aqueous_solubility_micrograms_per_ml': table, 'table_method_reference': 'R48', 'method_source': source2, 'method_doi': '10.1016/j.bmc.2019.05.037',
        'method_full_article_sha256': digest2, 'assay': 'kinetic solubility', 'stock_mM_in_DMSO': 10, 'nominal_final_uM': 150, 'buffer': '100 mM phosphate', 'pH': 7.4, 'incubation_hours': 6, 'temperature': 'room temperature', 'readout': 'UV absorbance', 'replicates': 2}
(raw/'table2_conditions_source.json').write_text(json.dumps(meta, indent=2)+'\n')
