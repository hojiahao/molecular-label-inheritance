"""Prepare the retrospective logD example, omitting every held-out recipient value."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from assay_triage import features, load_panels, read
from route_edits import INPUT_COLUMNS


def counts(training):
    aggregate = defaultdict(Counter)
    for pair, error in training:
        aggregate[pair.substitution][error] += 1
    return [[*key, value[0], value[1]] for key, value in sorted(aggregate.items())]


def main():
    development, panels = load_panels()
    panel = ('logD', 'AstraZeneca')
    candidates = panels[panel]
    ids = {i for p in candidates for i in (p.parent, p.child)}
    ext = [(p,e) for p,e in development if p.parent not in ids and p.child not in ids]
    pairs = {(p.parent,p.child):p for p in candidates}
    cal, test = [], set()
    for row in read(ROOT / 'outputs/assay_triage/split.csv'):
        if (row['property'],row['source']) != panel:
            continue
        key = row['parent'],row['child']
        if row['partition'] == 'test':
            test.add(key)
        elif row['outcome'] != 'unresolved':
            cal.append((pairs[key],int(row['outcome']=='error')))
    model = dict(property=panel[0],source=panel[1],tolerance_log10=1,
                 external=counts(ext),local=counts(cal))
    (HERE/'calibration.json').write_text(json.dumps(model,indent=1)+'\n')
    inputs = {}
    for row in read(ROOT / 'outputs/logd/ranked_cases.csv'):
        if row['population'] != 'fully_disjoint':
            continue
        p=features(row)
        key=p.parent,p.child
        if key in test:
            forward=row['parent']==p.parent
            left,right=('parent','child') if forward else ('child','parent')
            inputs[key] = dict(parent=p.parent,child=p.child,parent_value=row[left+'_logd'],
                               parent_fragment=row[left+'_fragment'],child_fragment=row[right+'_fragment'],
                               scaffold=p.scaffold,similarity=p.similarity)
    if set(inputs) != test: raise ValueError('Incomplete test feature recovery.')
    with (HERE/'candidates.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=INPUT_COLUMNS,lineterminator='\n')
        writer.writeheader()
        writer.writerows(inputs[key] for key in sorted(inputs))


if __name__ == '__main__':
    main()
