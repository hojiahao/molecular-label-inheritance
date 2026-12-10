"""Qualify source records, audit identity overlap and enumerate structure-only pairs."""
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from audit import OUT, RAW
from chemistry import matched_pairs, structure
from fetch_logd import main as verify_chembl
from logd_identity import PRIOR_NAMES
from source_ranking import read, write

DEST = OUT / "logd"
RAW_LOGD = RAW / "logd"


def main(prior_csv):
    DEST.mkdir(exist_ok=True)
    verify_chembl()
    official = RAW_LOGD / "Lipophilicity.csv"
    by_id, by_smi = set(), set()
    for r in read(official):
        val = Decimal(r["exp"])
        by_id.add((r["CMPD_CHEMBLID"], val))
        info = structure(r["smiles"])
        if info:
            by_smi.add((info[1], val))
    source_keys = defaultdict(set)
    with prior_csv.open() as stream:
        for r in csv.DictReader(stream):
            source_keys[r["source"]].add(r["connectivity"])
    assert set(source_keys) == set(PRIOR_NAMES)
    source_keys["AqSolDB A-F raw union"] = set.union(*(source_keys[f"dataset-{s}.csv"] for s in "ABCDEF"))
    source_keys["AqSolDB G-I raw union"] = set.union(*(source_keys[f"dataset-{s}.csv"] for s in "GHI"))
    source_keys["any previous raw source"] = set.union(*source_keys.values())
    train = [r for r in read(OUT / "pairs.csv") if r["split"] == "dev"]
    source_keys["AqSolDB A-F paired training"] = {r[k] for r in train for k in ("parent", "child")}
    assert source_keys["AqSolDB A-F paired training"] <= source_keys["AqSolDB A-F raw union"]
    records = read(RAW_LOGD / "activities.csv")
    raw_forms = defaultdict(set)
    for r in records:
        info = structure(r["canonical_smiles"])
        if info:
            raw_forms[info[0]].add(info[1])
    trace = []
    measurements = defaultdict(list)
    for r in records:
        info = structure(r["canonical_smiles"])
        value = Decimal(r["standard_value"]) if r["standard_value"] else None
        matching = []
        if (r["molecule_chembl_id"], value) in by_id:
            matching.append("id")
        if info and (info[1], value) in by_smi:
            matching.append("isomeric_smiles")
        if not info:
            reason = "invalid_structure"
        elif len(raw_forms[info[0]]) > 1:
            reason = "ambiguous_isomeric_form"
        elif not info[2]:
            reason = "ineligible_structure_or_empty_scaffold"
        elif (r["standard_type"] != "LogD7.4" or r["standard_units"]
              or r["standard_relation"] not in ("", "=")):
            reason = "different_type_unit_relation"
        elif (r["potential_duplicate"] != "0" or r["data_validity_comment"]
              or r["activity_comment"].lower() not in ("", "active")):
            reason = "quality_flag"
        elif value is None or not value.is_finite() or not Decimal("-1.5") < value < Decimal("4.5"):
            reason = "outside_open_range"
        elif not matching:
            reason = "no_benchmark_match"
        else:
            reason = "eligible"
            measurements[info[0]].append((r["activity_id"], r["molecule_chembl_id"], value, info))
        trace.append(dict(activity_id=r["activity_id"], molecule_id=r["molecule_chembl_id"],
                          connectivity=info[0] if info else "", standard_relation=r["standard_relation"],
                          raw_logd=r["standard_value"], matched_by="|".join(matching), decision=reason))
    write(DEST / "record_decisions.csv", trace)
    endpoints = []
    for key, rr in sorted(measurements.items()):
        _, smi, scaf, _ = rr[0][3]
        values = [v[2] for v in rr]
        endpoints.append(dict(identity=key, smiles=smi, scaffold=scaf, logd=statistics.median(values),
                              n=len(rr), observed_range=max(values)-min(values), activity_ids="|".join(v[0] for v in rr),
                              molecule_ids="|".join(v[1] for v in rr), primary=int(key not in source_keys["AqSolDB A-F raw union"]),
                              fully_disjoint=int(key not in source_keys["any previous raw source"])))
    write(DEST / "endpoints.csv", endpoints)
    endpoint_index = {r["identity"]: r for r in endpoints}
    molecules = {r["identity"]: (r["smiles"], r["scaffold"]) for r in endpoints if r["primary"]}
    pairs = []
    for left, right, sim, scaf, core, lfrag, rfrag in matched_pairs(molecules):
        strict = endpoint_index[left]["fully_disjoint"] and endpoint_index[right]["fully_disjoint"]
        pairs.append(dict(parent=left, child=right, parent_fragment=lfrag, child_fragment=rfrag,
                          scaffold=scaf, core=core, similarity=sim, accepted_070=int(sim >= 0.70),
                          fully_disjoint=int(strict)))
    write(DEST / "structural_pairs.csv", pairs)
    screened = [r for r in pairs if r["accepted_070"]]
    accepted_ids = {r[e] for r in screened for e in ("parent", "child")}
    overlap = []
    for name, keys in sorted(source_keys.items()):
        overlap.append(dict(source=name, prior_identities=len(keys),
                            eligible_logd_identities=len(endpoint_index), intersect_eligible=len(endpoint_index.keys() & keys),
                            primary_screened_ids=len(accepted_ids), intersect_primary_screened_ids=len(keys & accepted_ids),
                            primary_pairs_touch_source=sum(r["parent"] in keys or r["child"] in keys for r in screened)))
    write(DEST / "overlap.csv", overlap)
    meta = dict(raw_rows=len(records), literal_equal_rows=sum(r["standard_relation"] == "=" for r in records),
                record_decisions=Counter(r["decision"] for r in trace), matching=Counter(r["matched_by"] for r in trace),
                raw_relations=Counter(r["standard_relation"] for r in records),
                raw_connectivities=len(raw_forms), ambiguous_connectivities=sum(len(v) > 1 for v in raw_forms.values()),
                unique_eligible=len(endpoints), primary_endpoints=len(molecules),
                fully_disjoint_endpoints=sum(r["fully_disjoint"] for r in endpoints),
                repeat_endpoints=sum(r["n"] > 1 for r in endpoints),
                primary_candidates=len(pairs), fully_disjoint_candidates=sum(r["fully_disjoint"] for r in pairs))
    (DEST / "records.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
