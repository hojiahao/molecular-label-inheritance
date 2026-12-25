"""Assess the support of calibration edits and the sensitivity of frozen copy actions."""
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import chain

import numpy as np
from rdkit import Chem

from calibrated_pairs import DEST, ENDPOINTS, panel, context_scores, save
from assay_triage import OUT, read
from chemistry import cuts
from expansion_budget import auc
from triage_downstream import point_readouts


def attachment(row, smiles):
    a, b = smiles[row['parent']], smiles[row['child']]
    # Reconstruct the same maximal common core and deterministic tie break.
    matches = []
    for core, fragment, size, capped in cuts(a):
        if capped == b:
            matches.append((-size,core,fragment,'H'))
        for other, target, _, _ in cuts(b):
            if core == other and fragment != target:
                matches.append((-size,core,fragment,target))
    for core, fragment, size, capped in cuts(b):
        if capped == a:
            matches.append((-size,core,'H',fragment))
    cuts.cache_clear()
    _, core, left, right = min(matches)
    if sorted((left,right)) != [row['fragment1'],row['fragment2']]:
        raise ValueError(f'Fragment mismatch at {row["parent"]}')
    mol = Chem.MolFromSmiles(core)
    marker, = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]
    anchor, = marker.GetNeighbors()
    distances = Chem.GetDistanceMatrix(mol)[anchor.GetIdx()]
    return tuple(Chem.MolFragmentToSmiles(mol,atomsToUse=np.flatnonzero(distances<=radius).tolist(),
                                         rootedAtAtom=marker.GetIdx()) for radius in (1,2,3))


def copy_mask(test, scores):
    keys = [(r['parent'],r['child']) for r in test]
    shortlist = sorted(range(len(test)),key=lambda j:(-float(test[j]['similarity']),*keys[j]))[:len(test)*6//10]
    ordered = sorted(shortlist,key=lambda j:(scores[j],*keys[j]),reverse=True)
    mask = np.zeros(len(test),bool)
    mask[ordered[len(test)//10:]] = True
    return mask


def error_labels(endpoint, test, tolerance):
    if tolerance == 1:
        return np.array([int(r['error']) for r in test])
    if endpoint.startswith('AZ-'):
        points = {key:item[0] for key,item in point_readouts(endpoint[3:],'AstraZeneca').items()}
    else:
        points = {r['identity']:float(r['value']) for r in read(OUT/'expansion_transfer/endpoints.csv')
                  if r['property'] == endpoint}
    return np.array([int(abs(Decimal(str(points[r['parent']]))-
                             Decimal(str(points[r['child']])))>Decimal(str(tolerance))) for r in test])


def study(endpoint):
    train, test, smiles = panel(endpoint)
    local, support = context_scores(train,test)
    labels = error_labels(endpoint,test,1)
    sim = np.array([float(r['similarity']) for r in test])
    scores = {'local':local, 'similarity':-sim}
    for row in chain(train,test):
        row['context'] = attachment(row,smiles)
    coverage = []
    for radius in range(1,4):
        def key(row):
            return row['fragment1'],row['fragment2'],row['context'][radius-1]
        counts = defaultdict(Counter)
        for row in train:
            counts[key(row)][int(row['error'])] += 1
        hits = [counts[key(row)] for row in test]
        # Fallback is external risk, so no calibration label enters twice.
        name = f'environment_{radius}'
        scores[name] = np.array([(group[1]+5*float(r['aq_history']))/(sum(group.values())+5)
                                  for group,r in zip(hits,test)])
        coverage.append(dict(endpoint=endpoint,radius=radius,known=sum(bool(h) for h in hits),
                             n=len(test),auc=auc(scores[name],labels),
                             errors=labels[copy_mask(test,scores[name])].sum()))
    turnover = []
    mask = {method:copy_mask(test,v) for method,v in scores.items()}
    for tag,keep in [('no_support',support==0), ('seen',support>0),
                     ('only_local_copies',mask['local'] & ~mask['similarity']),
                     ('only_similarity_copies',mask['similarity'] & ~mask['local'])]:
        turnover.append(dict(endpoint=endpoint,stratum=tag,n=keep.sum(),errors=labels[keep].sum(),
                             local_copies=(mask['local'] & keep).sum(),
                             local_errors=labels[mask['local'] & keep].sum(),
                             similarity_copies=(mask['similarity'] & keep).sum(),
                             similarity_errors=labels[mask['similarity'] & keep].sum()))
    sensitivity = []
    for tau in (.5,1,1.5):
        error = error_labels(endpoint,test,tau)
        for cutoff in (.70,.75,.80):
            keep = sim>=cutoff
            subset = [r for j,r in enumerate(test) if keep[j]]
            for method in ('local','similarity'):
                selected = copy_mask(subset,scores[method][keep])
                sensitivity.append(dict(endpoint=endpoint,cutoff=cutoff,tau=tau,
                                        method=method,n=len(subset),copies=selected.sum(),
                                        errors=error[keep][selected].sum()))
    return coverage,turnover,sensitivity


if __name__ == '__main__':
    DEST.mkdir(exist_ok=True)
    results = [study(endpoint) for endpoint in ENDPOINTS]
    for name,rows in zip(('context','support','sensitivity'),zip(*results)):
        save(name+'.csv',list(chain.from_iterable(rows)))
