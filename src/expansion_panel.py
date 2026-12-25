"""Build frozen scaffold partitions and evaluate physical-property risks."""
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import csv
import json
import math
import sys

import numpy as np
import rdkit

from assay_triage import Features, History, OUT, ROOT, digest, features, read, unique_pairs
from chemistry import matched_pairs, structure
from expansion_extract import EXTRACT, SOURCE_HASH, URL

DEST = OUT / "expansion_transfer"
PROPERTIES = ("KSOL", "LogD")
PLAN = ROOT / "protocol/expansion_transfer.md"


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def write(name, rows):
    with (DEST / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def eligible_records():
    forms = defaultdict(set)
    points = defaultdict(lambda: defaultdict(list))
    audit = {prop: Counter() for prop in PROPERTIES}
    for row in read(EXTRACT):
        info = structure(row["SMILES"])
        if info:
            key, smiles, scaffold, _ = info
            forms[key].add(smiles)
        for prop in PROPERTIES:
            value = row[prop].strip()
            if not value:
                audit[prop]["missing"] += 1
            elif value.startswith(("<", ">")):
                audit[prop]["censored"] += 1
            elif not info or not scaffold:
                audit[prop]["invalid_structure"] += 1
            else:
                number = Decimal(value)
                if not number.is_finite() or (prop == "KSOL" and number <= 0):
                    audit[prop]["invalid_value"] += 1
                    continue
                points[prop][key].append((row["Molecule Name"], number, smiles, scaffold))
    readings = {}
    records = {}
    rows = []
    for prop in PROPERTIES:
        readings[prop] = {}
        for key, matches in sorted(points[prop].items()):
            if len(forms[key]) != 1 or len({r[1] for r in matches}) != 1:
                audit[prop]["ambiguous"] += len(matches)
                continue
            source_id, value, smiles, scaffold = matches[0]
            readings[prop][key] = value
            records[key] = smiles, scaffold
            audit[prop]["kept"] += 1
            audit[prop]["repeated"] += len(matches) - 1
            y = math.log10(float(value)) - 6 if prop == "KSOL" else float(value)
            rows.append(dict(property=prop, identity=key, record=source_id, raw=value,
                             value=y, smiles=smiles, scaffold=scaffold))
    write("endpoints.csv", rows)
    print("Reading audit", audit, flush=True)
    return records, readings, audit


def wrong(prop, a, b):
    if prop == "KSOL":
        return int(max(a, b) > 10 * min(a, b))
    return int(abs(a - b) > 1)


def main():
    inputs = {EXTRACT: "745fac0ac24e3eb71dd167ad698d261e087131a555186976b9bea3bfa414a513",
              OUT / "pairs.csv": "4df5e461a808ee246342b08f9ecf47207197ca8758514a40ad7e61d1bb091436",
              PLAN: PLAN.with_suffix(".md.sha256").read_text().split()[0]}
    for path, expected in inputs.items():
        if checksum(path) != expected:
            raise ValueError(f"Checksum mismatch in {path}")
    DEST.mkdir(parents=True, exist_ok=True)
    structures, values, audit = eligible_records()
    target_scaffolds = {scaffold for _, scaffold in structures.values()}
    dev = [(features(r), int(r["error_gt_1"])) for r in read(OUT / "pairs.csv")
           if r["split"] == "dev"]
    external = [(p, y) for p, y in dev if p.parent not in structures and p.child not in structures
                and p.scaffold not in target_scaffolds]
    prior = History(external)
    base = prior.total[1] / len(external)
    screened = defaultdict(list)
    for a, b, similarity, scaffold, _, frag_a, frag_b in matched_pairs(structures):
        if similarity < .70:
            continue
        pair = Features(a, b, scaffold, similarity, tuple(sorted((frag_a, frag_b))))
        for prop, table in values.items():
            if a in table and b in table:
                screened[prop].append(pair)

    cases, panels = [], []
    for prop in PROPERTIES:
        selected = unique_pairs(screened[prop])
        calibration, test = [], []
        for pair in selected:
            bucket = int(digest("split-v1", pair.scaffold), 16) % 10
            (calibration if bucket < 4 else test).append(pair)
        assert len({i for p in selected for i in (p.parent, p.child)}) == 2 * len(selected)
        assert {p.scaffold for p in calibration}.isdisjoint(p.scaffold for p in test)
        labels = values[prop]
        local = History([(p, wrong(prop, labels[p.parent], labels[p.child])) for p in calibration])
        summary = dict(property=prop, external_n=len(external), external_errors=prior.total[1],
                       external_mean=base, eligible=len(screened[prop]), calibration=len(calibration),
                       cal_errors=local.total[1], test=len(test), scaffolds=len({p.scaffold for p in test}),
                       external_seen=sum(p.substitution in prior.edits for p in test),
                       local_seen=sum(p.substitution in local.edits for p in test))
        panels.append(summary)
        print(summary, flush=True)
        for partition, pairs in (("calibration", calibration), ("test", test)):
            for p in pairs:
                frozen = prior.risk(p, base)
                cases.append(dict(property=prop, partition=partition, parent=p.parent, child=p.child,
                                  scaffold=p.scaffold, similarity=p.similarity,
                                  fragment1=p.substitution[0], fragment2=p.substitution[1],
                                  aq_history=frozen, local_history=local.risk(p, frozen) if partition == "test" else "",
                                  error=wrong(prop, labels[p.parent], labels[p.child])))
    write("pairs.csv", cases)
    write("panels.csv", panels)
    meta = dict(python=sys.version.split()[0], rdkit=rdkit.__version__, numpy=np.__version__,
                source=URL, source_sha256=SOURCE_HASH, counts=audit,
                inputs={str(k.relative_to(ROOT)): v for k, v in inputs.items()},
                development_n=len(dev), retained_history=len(external),
                target_identities=len(structures), target_scaffolds=len(target_scaffolds))
    (DEST / "run.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
