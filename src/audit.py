"""Replay a frozen structural verifier on measured aqueous-solubility pairs."""

import csv
import json
import math
import statistics as stat
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import rdkit
from chemistry import matched_pairs, structure

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "outputs"
BIO = "LOG SOLUBILITY PH 6.8 (ug/mL)"


def read(name):
    with (RAW / name).open(encoding="utf-8-sig") as file:
        yield from csv.DictReader(file)


def write(name, rows):
    rows = list(rows)
    with (OUT / name).open("w", newline="") as file:
        if rows:
            w = csv.DictWriter(file, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


@dataclass
class Record:
    id: str
    smiles: str
    scaffold: str
    value: float
    limit: bool = False


def collapse(rows):
    if len({r.smiles for r in rows}) != 1:
        return None
    r = rows[0]
    return Record(
        "|".join(sorted(x.id for x in rows)),
        r.smiles,
        r.scaffold,
        stat.median(x.value for x in rows),
        any(x.limit for x in rows),
    )


def collect_pairs(panel, source, records, temperature="", method="unreported", ph="", split=""):
    molecules = {key: (r.smiles, r.scaffold) for key, r in records.items()}
    result = []
    for left, right, sim, scaf, core, lvar, rvar in matched_pairs(molecules):
        a, b = records[left], records[right]
        diff = abs(a.value - b.value)
        result.append(
            dict(
                panel=panel,
                split=split,
                source=source,
                temperature_K=temperature,
                method=method,
                nominal_pH=ph,
                parent=left,
                child=right,
                parent_raw_ids=a.id,
                child_raw_ids=b.id,
                parent_smiles=a.smiles,
                child_smiles=b.smiles,
                scaffold=scaf,
                core=core,
                parent_fragment=lvar,
                child_fragment=rvar,
                similarity=sim,
                accepted_070=int(sim >= 0.7),
                parent_logs=a.value,
                child_logs=b.value,
                abs_delta=diff,
                error_gt_1=int(diff > 1),
                edge_of_assay=int(a.limit or b.limit),
            )
        )
    return result


def aqsol(coverage, repeats):
    source_keys = defaultdict(set)
    records = defaultdict(lambda: defaultdict(list))
    metadata = {}
    all_keys = set()
    for s in "ABCDEFGHI":
        raw = list(read(f"dataset-{s}.csv"))
        for r in raw:
            info = structure(r["SMILES"])
            repo_key = r["InChIKey"].split("-")[0]
            if repo_key:
                all_keys.add(repo_key)
            if not info:
                continue
            key, smi, scaf, _ = info
            all_keys.add(key)
            source_keys[key].add(s)
            if scaf and math.isfinite(float(r["Solubility"])):
                records[s][key].append(Record(r["ID"], smi, scaf, float(r["Solubility"])))
        metadata[s] = len(raw)
    pairs, selected = [], {}
    for s in "ABCDEFGHI":
        eligible = {}
        for key, rr in records[s].items():
            if len(source_keys[key]) != 1:
                continue
            r = collapse(rr)
            if r is None:
                continue
            eligible[key] = r
            if len(rr) > 1:
                values = [x.value for x in rr]
                repeats.append(
                    dict(
                        panel="AqSolDB",
                        source=s,
                        key=key,
                        n=len(values),
                        span=max(values) - min(values),
                        independent_replicates="unknown",
                    )
                )
        selected[s] = set(eligible)
        pairs_here = collect_pairs("AqSolDB", s, eligible, split="dev" if s <= "F" else "holdout")
        pairs.extend(pairs_here)
        coverage.append(
            dict(
                panel="AqSolDB",
                source=s,
                rows=metadata[s],
                unit="all source rows",
                unique_before_exclusion=sum(s in ss for ss in source_keys.values()),
                eligible_compounds=len(eligible),
                candidate_pairs=len(pairs_here),
            )
        )
    assert sum(map(len, selected.values())) == len(set.union(*selected.values()))
    return all_keys, pairs, selected


def bigsol(aq_keys, coverage):
    methods = {r["doi"]: r for r in read("BigSolDBv2.2_methods.csv")}
    solid = defaultdict(list)
    for r in read("BigSolDBv2.2_solid_forms.csv"):
        solid[r["doi"], r["CAS"], r["solid_form_label"]].append(r)
    groups, forms = defaultdict(lambda: defaultdict(list)), defaultdict(set)
    water_keys, eligible_keys, all_eligible = set(), set(), set()
    counts = Counter()
    for line, r in enumerate(read("BigSolDBv2.2.csv"), 2):
        counts["total"] += 1
        if r["SMILES_Solvent"] != "O" or r["Solvent"].lower() != "water":
            continue
        counts["water"] += 1
        info = structure(r["SMILES_Solute"])
        if not info:
            continue
        key, smi, scaf, _ = info
        water_keys.add(key)
        if not r["LogS(mol/L)"] or not math.isfinite(float(r["LogS(mol/L)"])):
            counts["missing_water_logs"] += 1
            continue
        doi = r["Source"]
        m = methods[doi]
        if not scaf or m["solubility_type"] != "equilibrium" or not m["method"].endswith("_static"):
            continue
        fs = solid[doi, r["CAS"], r["solid_form_label"]]
        if len(fs) != 1 or fs[0]["phase_change_observed"] not in {"none", "not_checked"}:
            continue
        t = float(r["Temperature_K"])
        g = (doi, t, m["method"])
        forms[g, key].add((r["CAS"], r["solid_form_label"]))
        groups[g][key].append(Record(str(line), smi, scaf, float(r["LogS(mol/L)"])))
    selected_pairs = {}
    all_pairs = {}
    for (doi, t, m), per_key in groups.items():
        endpoints = {}
        for key, rr in per_key.items():
            if len(forms[(doi, t, m), key]) == 1:
                record = collapse(rr)
                if record is not None:
                    endpoints[key] = record
        if not endpoints:
            continue
        all_eligible.update(endpoints)
        eligible_keys.update(set(endpoints) - aq_keys)
        for row in collect_pairs("BigSolDB", doi, endpoints, t, m, split="external"):
            pair = row["parent"], row["child"]
            sort_key = (abs(t - 298.15), doi, t)
            if pair not in all_pairs or sort_key < all_pairs[pair][0]:
                all_pairs[pair] = (sort_key, row)
            if set(pair).isdisjoint(aq_keys) and (
                pair not in selected_pairs or sort_key < selected_pairs[pair][0]
            ):
                selected_pairs[pair] = (sort_key, row)
    for name, keys, pp in [
        ("all incl overlap", all_eligible, all_pairs),
        ("exclusive", eligible_keys, selected_pairs),
    ]:
        coverage.append(
            dict(
                panel="BigSolDB",
                source=name,
                rows=counts["water"],
                unit="pure-water rows",
                unique_before_exclusion=len(water_keys),
                eligible_compounds=len(keys),
                candidate_pairs=len(pp),
            )
        )
    return (
        water_keys,
        [r for _, r in selected_pairs.values()],
        [dict(r, panel="BigSolDB_all") for _, r in all_pairs.values()],
        counts,
    )


def biogen(exclude, coverage, repeats):
    rows = list(read("ADME_public_set_3521.csv"))
    measured = [r for r in rows if r[BIO].strip()]
    values = [float(r[BIO]) for r in measured]
    limits = {min(values), max(values)}
    per_key = defaultdict(list)
    measured_keys = set()
    for r in measured:
        info = structure(r["SMILES"])
        if not info:
            continue
        key, smi, scaf, mw = info
        measured_keys.add(key)
        if not scaf or key in exclude:
            continue
        x = float(r[BIO])
        per_key[key].append(
            Record(r["Internal ID"], smi, scaf, x - 3 - math.log10(mw), x in limits)
        )
    records = {key: r for key, rr in per_key.items() if (r := collapse(rr)) is not None}
    for key, r in records.items():
        rr = per_key[key]
        if len(rr) > 1:
            v = [x.value for x in rr]
            repeats.append(
                dict(
                    panel="Biogen",
                    source="pH6.8",
                    key=key,
                    n=len(rr),
                    span=max(v) - min(v),
                    independent_replicates="unknown",
                )
            )
    pairs = collect_pairs(
        "Biogen", "Fang2023", records, method="Biogen solubility assay", ph=6.8, split="external"
    )
    coverage.append(
        dict(
            panel="Biogen",
            source="Fang2023",
            rows=len(measured),
            unit="rows with solubility",
            unique_before_exclusion=len(measured_keys),
            eligible_compounds=len(records),
            candidate_pairs=len(pairs),
        )
    )
    return (
        pairs,
        measured_keys,
        dict(
            all_rows=len(rows),
            measured=len(measured),
            min_log_ug_ml=min(values),
            max_log_ug_ml=max(values),
            overlap_keys=len(measured_keys & exclude),
        ),
    )


def az(exclude, coverage, repeats):
    rows = list(read("CHEMBL3301364.csv"))
    measured_keys = set()
    per_key = defaultdict(list)
    valid = 0
    for r in rows:
        info = structure(r["canonical_smiles"])
        if not info:
            continue
        key, smi, scaf, _ = info
        measured_keys.add(key)
        if (
            r["standard_type"] != "Solubility"
            or r["standard_units"] != "nM"
            or r["standard_relation"] not in {"", "="}
            or r["data_validity_comment"]
            or r["activity_comment"]
            or r["potential_duplicate"] not in {"", "0"}
            or not r["standard_value"]
        ):
            continue
        x = float(r["standard_value"])
        if not 100 < x < 1500000:
            continue
        valid += 1
        if key in exclude or not scaf:
            continue
        per_key[key].append(Record(r["activity_id"], smi, scaf, math.log10(x) - 9))
    records = {key: r for key, rr in per_key.items() if (r := collapse(rr)) is not None}
    for key, r in records.items():
        rr = per_key[key]
        if len(rr) > 1:
            v = [x.value for x in rr]
            repeats.append(
                dict(
                    panel="AstraZeneca",
                    source="CHEMBL3301364",
                    key=key,
                    n=len(rr),
                    span=max(v) - min(v),
                    independent_replicates="unknown",
                )
            )
    pairs = collect_pairs(
        "AstraZeneca",
        "CHEMBL3301364",
        records,
        method="pH7.4 buffer, solid starting material",
        ph=7.4,
        split="external",
    )
    coverage.append(
        dict(
            panel="AstraZeneca",
            source="CHEMBL3301364",
            rows=len(rows),
            unit="assay activity rows",
            unique_before_exclusion=len(measured_keys),
            eligible_compounds=len(records),
            candidate_pairs=len(pairs),
        )
    )
    return pairs, dict(
        all_rows=len(rows),
        qualified_measurement_rows=valid,
        overlap_keys=len(measured_keys & exclude),
    )


def summarize(name, rows, sim, tau):
    acc = [r for r in rows if r["similarity"] >= sim]
    ordered = sorted(acc, key=lambda r: (-r["similarity"], r["parent"], r["child"]))
    seen = set()
    disjoint = []
    for r in ordered:
        keys = {r["parent"], r["child"]}
        if seen.isdisjoint(keys):
            seen.update(keys)
            disjoint.append(r)
    parents = {}

    def representative(k):
        while parents.setdefault(k, k) != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    for r in acc:
        a, b = representative(r["parent"]), representative(r["child"])
        parents[b] = a
    comps = defaultdict(list)
    for r in acc:
        comps[representative(r["parent"])].append(int(r["abs_delta"] > tau))
    group_counts = [(sum(v), len(v)) for v in comps.values()]
    low, high = "", ""
    if len(group_counts) >= 5:
        arr = np.array(group_counts)
        rng = np.random.default_rng(20261209)
        sums = arr[rng.integers(len(arr), size=(2000, len(arr)))].sum(axis=1)
        low, high = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
    errors = sum(r["abs_delta"] > tau for r in acc)
    return dict(
        group=name,
        cutoff=sim,
        tolerance=tau,
        candidates=len(rows),
        accepted=len(acc),
        unique_molecules=len(parents),
        components=len(comps),
        scaffolds=len({r["scaffold"] for r in acc}),
        errors=errors,
        risk=errors / len(acc) if acc else "",
        bootstrap_025=low,
        bootstrap_975=high,
        boundary_within_010=sum(abs(r["abs_delta"] - tau) <= 0.10 for r in acc),
        endpoint_disjoint_n=len(disjoint),
        endpoint_disjoint_errors=sum(r["abs_delta"] > tau for r in disjoint),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    coverage, repeats = [], []
    aq_keys, aq, subsets = aqsol(coverage, repeats)
    water_keys, big, big_all, big_counts = bigsol(aq_keys, coverage)
    bio, bio_keys, bio_counts = biogen(aq_keys | water_keys, coverage, repeats)
    az_pairs, az_counts = az(aq_keys | water_keys | bio_keys, coverage, repeats)
    p = aq + big + bio + az_pairs
    split_keys = defaultdict(set)
    for r in p:
        split_keys[r["panel"], r["split"]].update([r["parent"], r["child"]])
    for a, b in combinations(split_keys.values(), 2):
        assert not a & b
    groups = {f"AqSolDB {s}": [r for r in aq if r["source"] == s] for s in "ABCDEFGHI"}
    groups.update(
        {
            "AqSolDB A-F": [r for r in aq if r["split"] == "dev"],
            "AqSolDB G-I": [r for r in aq if r["split"] == "holdout"],
            "BigSolDB exclusive": big,
            "BigSolDB incl overlap": big_all,
            "AstraZeneca": az_pairs,
            "Biogen": bio,
            "Biogen interior": [r for r in bio if not r["edge_of_assay"]],
        }
    )
    summaries = [
        summarize(name, rows, sim, tau)
        for name, rows in groups.items()
        for sim in [0.6, 0.7, 0.8]
        for tau in [0.5, 1.0, 1.5]
    ]
    write("coverage.csv", coverage)
    write("pairs.csv", p)
    write("bigsol_including_overlap.csv", big_all)
    write("repeated_records.csv", repeats)
    write("thresholds.csv", summaries)
    meta = dict(
        python=sys.version,
        rdkit=rdkit.__version__,
        numpy=np.__version__,
        aq_all_keys=len(aq_keys),
        bigsol_counts=big_counts,
        biogen_counts=bio_counts,
        az_counts=az_counts,
    )
    (OUT / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    for r in summaries:
        if r["cutoff"] == 0.7 and r["tolerance"] == 1.0:
            print(
                r["group"],
                r["candidates"],
                r["accepted"],
                r["errors"],
                r["components"],
                r["unique_molecules"],
                r["risk"],
                flush=True,
            )


if __name__ == "__main__":
    main()
