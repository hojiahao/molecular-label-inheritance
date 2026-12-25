"""Build a paper- and scaffold-disjoint panel of within-assay solubility pairs."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

from assay_triage import Features, History, OUT, ROOT, digest, features, read, unique_pairs
from chemistry import matched_pairs, structure

DEST = OUT / "independent_release"
EXTRACT = DEST / "activities.csv.gz"
EXCLUSIONS = DEST / "prior_fingerprints.txt.gz"
OLD_ENDPOINTS = [OUT / name / "endpoints.csv" for name in
                 ("logd", "source_extension", "expansion_transfer")]
OLD_AZ = ROOT / "data/raw/CHEMBL3301364.csv"
SNAPSHOT = "7b59a77a75785c6612423baac9fad546dc9175a847e996df2c77d57c3eb80019"
FIELDS = ("activity_id", "document_chembl_id", "assay_chembl_id", "molecule_chembl_id",
          "canonical_smiles", "standard_type", "standard_relation", "standard_units",
          "standard_value", "data_validity_comment", "activity_comment")


def csv_bytes(rows, columns):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def project(raw):
    pages = sorted(raw.glob("activities_*.json"))
    checksum = hashlib.sha256()
    records = []
    for page in pages:
        data = page.read_bytes()
        checksum.update(data)
        records.extend(json.loads(data)["activities"])
    if checksum.hexdigest() != SNAPSHOT:
        raise ValueError("Expected the original 31 ChEMBL 37 activity pages")
    return csv_bytes(records, FIELDS)


def previous_cohorts(older_pairs):
    ids, scaffolds = set(), set()
    for path in OLD_ENDPOINTS:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                ids.add(row["identity"])
                scaffolds.add(row["scaffold"])
    for row in read(OLD_AZ):
        info = structure(row["canonical_smiles"])
        if info:
            ids.add(info[0])
            scaffolds.add(info[2])
    for row in older_pairs:
        ids.update((row["parent"], row["child"]))
        scaffolds.add(row["scaffold"])
    # Namespace the two feature types. The anonymous bundle need not redistribute
    # the complete source endpoint tables or their measurement values.
    keys = {digest("identity", key) for key in ids}
    keys.update(digest("scaffold", scaffold) for scaffold in scaffolds if scaffold)
    return ("\n".join(sorted(keys)) + "\n").encode()


def molar(row, mw):
    if (row["standard_type"] != "Solubility" or row["standard_relation"] != "="
            or row["data_validity_comment"] or row["activity_comment"]
            or not row["standard_value"]):
        return None
    value = Decimal(row["standard_value"])
    if not value.is_finite() or value <= 0:
        return None
    if row["standard_units"] == "nM":
        return value / Decimal(10**9)
    if row["standard_units"] == "ug.mL-1":
        return value / (1000 * Decimal(str(mw)))
    return None


def eligible(rows, exclusions, counts):
    grouped = defaultdict(list)
    forms = defaultdict(set)
    for row in rows:
        info = structure(row["canonical_smiles"])
        if not info or not info[2]:
            counts["invalid_structure_rows"] += 1
            continue
        key, smiles, scaffold, mw = info
        forms[key].add(smiles)
        if digest("identity", key) in exclusions or digest("scaffold", scaffold) in exclusions:
            counts["excluded_prior_cohort_rows"] += 1
            continue
        grouped[row["assay_chembl_id"], key].append((row, smiles, scaffold, molar(row, mw)))

    assays = defaultdict(dict)
    for (assay, key), observations in grouped.items():
        values = {obs[3] for obs in observations}
        if None in values or len(values) != 1 or len(forms[key]) != 1:
            counts["unusable_measurement_or_isomer_rows"] += len(observations)
            continue
        counts["duplicate_rows"] += len(observations) - 1
        assays[assay][key] = min(observations, key=lambda obs: int(obs[0]["activity_id"]))
        counts["retained_rows"] += 1
    return assays


def match(assays, counts):
    candidates = {}
    for assay, records in sorted(assays.items()):
        molecules = {key: (obs[1], obs[2]) for key, obs in records.items()}
        for left, right, similarity, scaffold, _, f1, f2 in matched_pairs(molecules):
            if similarity < 0.70:
                continue
            counts["eligible_edges_with_repeats"] += 1
            pair = Features(left, right, scaffold, similarity, tuple(sorted((f1, f2))))
            priority = digest("solubility-assay-v1", left, right, assay)
            if pair not in candidates or priority < candidates[pair][0]:
                candidates[pair] = priority, assay
    counts["eligible_edges"] = len(candidates)
    return [(p, candidates[p][1]) for p in unique_pairs(candidates)]


def components(edges):
    """Group the bipartite document-scaffold graph without using outcomes."""
    graph = defaultdict(set)
    for document, scaffold in edges:
        graph[document].add(scaffold)
        graph[scaffold].add(document)
    assigned = {}
    for root in sorted(graph):
        if root in assigned:
            continue
        members = {root}
        frontier = [root]
        while frontier:
            for neighbor in graph[frontier.pop()]:
                if neighbor not in members:
                    members.add(neighbor)
                    frontier.append(neighbor)
        canonical = min(item for item in members if not item.startswith("CHEMBL"))
        assigned.update(dict.fromkeys(members, canonical))
    return assigned


def materialize(pairs, assays, history):
    membership = components((assays[assay][p.parent][0]["document_chembl_id"], p.scaffold)
                            for p, assay in pairs)
    base = history.total[1] / sum(history.total.values())
    for p, assay in pairs:
        parent, smi_a, _, y_a = assays[assay][p.parent]
        child, smi_b, _, y_b = assays[assay][p.child]
        if parent["document_chembl_id"] != child["document_chembl_id"]:
            raise ValueError("A pair crosses source documents")
        component = digest("split-v1", membership[p.scaffold])
        partition = "calibration" if int(component, 16) % 10 < 4 else "test"
        yield dict(endpoint="CHEMBL_KSOL", partition=partition, parent=p.parent, child=p.child,
                   scaffold=p.scaffold, similarity=p.similarity, error=int(max(y_a, y_b) > 10 * min(y_a, y_b)),
                   parent_smiles=smi_a, child_smiles=smi_b, fragment1=p.substitution[0],
                   fragment2=p.substitution[1], aq_history=history.risk(p, base),
                   parent_value=math.log10(float(y_a)), child_value=math.log10(float(y_b)),
                   document=parent["document_chembl_id"], assay=assay, component=component,
                   parent_activity=parent["activity_id"], child_activity=child["activity_id"])


def audit(pairs, exclusions):
    selected = [r[c] for r in pairs for c in ("parent", "child")]
    if len(set(selected)) != len(selected) or any(digest("identity", key) in exclusions for key in selected):
        raise ValueError("A compound overlaps an earlier cohort or another matched pair")
    if any(digest("scaffold", r["scaffold"]) in exclusions for r in pairs):
        raise ValueError("An earlier scaffold remains in the new panel")
    sizes = {}
    for side in ("calibration", "test"):
        sizes[side] = sum(r["partition"] == side for r in pairs)
        if not sizes[side]:
            raise ValueError(f"Empty {side} partition")
    for field in ("scaffold", "document", "assay", "component"):
        calibration = {r[field] for r in pairs if r["partition"] == "calibration"}
        test = {r[field] for r in pairs if r["partition"] == "test"}
        if calibration & test:
            raise ValueError(f"Overlapping {field}")
        sizes[field] = dict(calibration=len(calibration), test=len(test), overlap=0)
    return sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Directory of archived ChEMBL 37 activity JSON pages")
    parser.add_argument("--check", action="store_true", help="Compare with the archived outputs")
    args = parser.parse_args()
    raw = project(args.raw) if args.raw else gzip.decompress(EXTRACT.read_bytes())
    records = list(csv.DictReader(io.StringIO(raw.decode())))
    if len({r["activity_id"] for r in records}) != len(records) or len(records) != 11141:
        raise ValueError("Unexpected ChEMBL activity count or duplicate activity")
    counts = Counter(source_rows=len(records), source_assays=len({r["assay_chembl_id"] for r in records}))
    older_pairs = read(OUT / "pairs.csv")
    history = History((features(r), int(r["error_gt_1"])) for r in older_pairs if r["split"] == "dev")
    rebuild = args.raw or all(path.is_file() for path in [*OLD_ENDPOINTS, OLD_AZ])
    index = previous_cohorts(older_pairs) if rebuild else gzip.decompress(EXCLUSIONS.read_bytes())
    exclusions = set(index.decode().splitlines())
    assays = eligible(records, exclusions, counts)
    pairs = list(materialize(match(assays, counts), assays, history))
    sizes = audit(pairs, exclusions)
    table = csv_bytes(pairs, pairs[0].keys())
    metadata = dict(source="ChEMBL 37", license="CC BY-SA 3.0", activity_pages_sha256=SNAPSHOT,
                    extract_uncompressed_sha256=hashlib.sha256(raw).hexdigest(),
                    prior_fingerprints_sha256=hashlib.sha256(index).hexdigest(),
                    prior_fingerprints=len(exclusions),
                    pairs_sha256=hashlib.sha256(table).hexdigest(), counts=dict(counts), split=sizes,
                    previous_identity_overlap=0, previous_scaffold_overlap=0, repeated_compounds=0)
    report = (json.dumps(metadata, sort_keys=True, indent=2) + "\n").encode()
    expected = {DEST / "pairs.csv": table, DEST / "chembl_audit.json": report}
    if args.check:
        if gzip.decompress(EXCLUSIONS.read_bytes()) != index:
            raise ValueError("Mismatched prior cohort exclusion keys")
        if gzip.decompress(EXTRACT.read_bytes()) != raw:
            raise ValueError("Mismatched source activity extract")
        for path, data in expected.items():
            if path.read_bytes() != data:
                raise ValueError(f"Mismatched output {path.name}")
    else:
        DEST.mkdir(parents=True, exist_ok=True)
        if args.raw:
            EXTRACT.write_bytes(gzip.compress(raw, mtime=0))
        if rebuild:
            EXCLUSIONS.write_bytes(gzip.compress(index, mtime=0))
        for path, data in expected.items():
            if not path.exists() or path.read_bytes() != data:
                path.write_bytes(data)
    print(report.decode(), end="")


if __name__ == "__main__":
    main()
