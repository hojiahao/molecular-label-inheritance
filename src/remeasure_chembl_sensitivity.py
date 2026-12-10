"""Inspect same-assay candidates sharing a standard InChIKey across thiol/thione drawings."""
import csv
import math
from rdkit import Chem
from rdkit.Chem import Descriptors

from remeasure_chembl_screen import OUT, ROOT, read_rows, write_csv


def main():
    records = {r['identity']: r for r in read_rows(OUT/'candidate_endpoint_records.csv')
               if r['source'] == 'chembl_target_identity' and r['assay'] == 'CHEMBL4677382'}
    output = []
    for p in read_rows(ROOT/'outputs/disagreement_followup/frame.csv'):
        if p['status_strict'] != 'unresolved' or not {p['parent'], p['child']} <= records.keys():
            continue
        row = {key: p[key] for key in ('pair_id', 'arm', 'selected')}
        values = {}
        for side in ('parent', 'child'):
            a = records[p[side]]
            assert a['full_key'] == p[side +
                                      '_full_inchikey'] and a['relation'] == '=' and a['units'] == 'ug.mL-1'
            mw = Descriptors.MolWt(Chem.MolFromSmiles(a['smi']))
            values[side] = float(a['value'])*1e-3/mw
            row[side+'_sid'] = p[side+'_sid']
            row[side+'_activity_id'] = a['accession']
            row[side+'_micrograms_per_ml'] = a['value']
            row[side+'_molecular_weight'] = mw
        logdiff = abs(math.log10(values['parent']/values['child']))
        row.update(abs_log10_diff_external=logdiff, fold_external=10**logdiff, decision_external_6h='error' if logdiff > 1 else 'within',
                   primary_eligible='no', reason='6 h vs 18-24 h prespecified; different tautomers drawn')
        output.append(row)
    assert len(output) == 4
    write_csv('six_hour_tautomer_sensitivity.csv', output[0].keys(), output)
    print([(r['arm'], r['selected'], round(r['fold_external'], 4)) for r in output])


if __name__ == '__main__':
    main()
