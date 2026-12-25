"""Compare downstream predictions after equal-budget three-action routing."""
import csv
from collections import defaultdict
from hashlib import sha256
import sys

import numpy as np
from rdkit import DataStructs

from assay_triage import History, OUT, assign_actions, load_panels
from chemistry import fingerprint

DEST=OUT/'triage_downstream'
METHODS=('anchors','similarity','aq_history','local_history')


def read(path):
    with path.open(newline='') as stream:
        yield from csv.DictReader(stream)


def write(name, rows):
    with (DEST/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def point_readouts(prop,source):
    if prop=='logD':
        return {r['identity']:(float(r['logd']),r['smiles']) for r in read(OUT/'logd/endpoints.csv')}
    result={}
    for r in read(OUT/'pairs.csv'):
        if r['panel']!=source:continue
        for end in ('parent','child'):
            v=float(r[end+'_logs']),r[end+'_smiles']
            key=r[end]
            if key in result and result[key]!=v:
                raise ValueError(f'Conflicting qualification for {key}')
            result[key]=v
    return result


def fit_panel(prop,source,pairs,dev):
    raw=point_readouts(prop,source)
    by_pair={(p.parent,p.child):p for p in pairs}
    split=defaultdict(list)
    for r in read(OUT/'assay_triage/split.csv'):
        if (r['property'],r['source'])==(prop,source):
            p=by_pair[r['parent'],r['child']]
            assert pairs[p] in ('error','within')
            split[r['partition']].append(p)
    known={p.scaffold for p in pairs}
    ids={i for p in pairs for i in (p.parent,p.child)}
    prior=History([(p,e) for p,e in dev if p.scaffold not in known and not {p.parent,p.child}&ids])
    local=History([(p,int(pairs[p]=='error')) for p in split['calibrate']])
    assert {p.scaffold for p in split['test']}.isdisjoint(p.scaffold for p in split['calibrate'])
    assert len({i for p in split['test'] for i in (p.parent,p.child)})==2*len(split['test'])
    fold={p:int(sha256(('triage-downstream-v1|'+p.scaffold).encode()).hexdigest(),16)%5 for p in split['test']}
    fps={i:fingerprint(raw[i][1]) for p in split['test'] for i in (p.parent,p.child)}
    preds,actions=[],[]
    meta=dict(property=prop,source=source)
    for j in range(5):
        training=sorted((p for p in fold if fold[p]!=j),key=lambda p:(p.parent,p.child))
        test=[p for p in fold if fold[p]==j]
        if not test: continue
        groups={p.scaffold for p in training}
        assert not groups & {p.scaffold for p in test}
        for method in METHODS:
            labels={p.parent:raw[p.parent][0] for p in training}
            if method!='anchors':
                assignment,_=assign_actions(training,prior,local,method,10)
                for action, members in assignment.items():
                    for p in sorted(members,key=lambda p:p.child):
                        if action=='copy': labels[p.child]=raw[p.parent][0]
                        if action=='retest': labels[p.child]=raw[p.child][0]
                        actions.append(dict(**meta,fold=j,method=method,parent=p.parent,child=p.child,action=action))
                assert len(assignment['retest'])==len(training)//10
            train=sorted(labels)
            training_fps=[fps[i] for i in train]
            for p in test:
                for i in (p.parent,p.child):
                    sim=DataStructs.BulkTanimotoSimilarity(fps[i],training_fps)
                    order=np.argsort(-np.asarray(sim),kind='stable')[:5]
                    yhat=float(np.mean([labels[train[k]] for k in order]))
                    preds.append(dict(**meta,fold=j,scaffold=p.scaffold,identity=i,method=method,
                                      measured=raw[i][0],prediction=yhat,abs_error=abs(yhat-raw[i][0])))
    summary=[]
    ref={r['identity']:r['abs_error'] for r in preds if r['method']=='similarity'}
    for method in METHODS:
        rows=[r for r in preds if r['method']==method]
        d=np.array([r['abs_error']-ref[r['identity']] for r in rows])
        groups,g=np.unique([r['scaffold'] for r in rows],return_inverse=True)
        sums=np.bincount(g,weights=d)
        counts=np.bincount(g)
        rng=np.random.default_rng(41091)
        draws=rng.integers(len(groups),size=(2000,len(groups)))
        ci=np.percentile(sums[draws].sum(axis=1)/counts[draws].sum(axis=1),[2.5,97.5])
        summary.append(dict(**meta,method=method,test_molecules=len(rows),test_scaffolds=len(groups),
           measured_slots_over_training_folds=sum(r['method']==method and r['action']=='retest' for r in actions),
           mae=float(np.mean([r['abs_error'] for r in rows])),mae_minus_similarity=float(d.mean()),
           delta_lower=float(ci[0]),delta_upper=float(ci[1]),external_prior_pairs=sum(prior.total.values())))
    return preds,actions,summary


def main():
    DEST.mkdir(exist_ok=True)
    dev,panels=load_panels()
    predictions,decisions,stats=[],[],[]
    for prop,source in [('logD','AstraZeneca'),('solubility','AstraZeneca'),('solubility','Biogen')]:
        p,a,s=fit_panel(prop,source,panels[prop,source],dev)
        predictions.extend(p)
        decisions.extend(a)
        stats.extend(s)
    write('predictions.csv',predictions)
    write('training_actions.csv',decisions)
    write('summary.csv',stats)


if __name__=='__main__':
    main()
