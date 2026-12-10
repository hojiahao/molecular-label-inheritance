"""Prepare blinded generator inputs or join a previously sealed list to the study registry."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict

from pubchem1996_records import DEST
from pubchem1996_summary import cluster_intervals

OUT = DEST.parent / "generated_replay"


def digest(identity):
    return hashlib.sha256(("solubility-generator-v1|"+identity).encode()).digest()


def parent_pool(identity):
    return digest(identity)[0] < 32


def read(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def save(name, rows):
    rows = list(rows)
    with (OUT/name).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def prepare():
    OUT.mkdir(exist_ok=True)
    counts = Counter()
    development = set()
    for r in read(DEST.parent/"pairs.csv"):
        if r["split"] != "dev":
            continue
        development.update((r["parent"], r["child"]))
        a, b = r["parent_fragment"], r["child_fragment"]
        for old, new in ((a, b), (b, a)):
            if old != "H":
                counts[old, new] += 1
    edits = sorted(counts.items(), key=lambda t: (-t[1], t[0]))[:12]
    save("edits.csv", [dict(rank=i, old_fragment=old, new_fragment=new, support=n)
                       for i, ((old, new), n) in enumerate(edits, 1)])
    pool = []
    for r in read(DEST/"endpoints.csv"):
        identity = r["identity"]
        assert identity not in development
        if parent_pool(identity) and r["qualifier"] == "=":
            pool.append(dict(parent=identity, smiles=r["smiles"], scaffold=r["scaffold"]))
    parents = sorted(pool, key=lambda r: digest(r["parent"]))[:2048]
    save("parents.csv", parents)
    print(len(parents), "selected from", len(pool), "point-measured parent-pool records", flush=True)


def summarize(name, rows):
    exact = [r for r in rows if r["status"] == "matched_point"]
    statuses = Counter(r["status"] for r in rows)
    outcomes = Counter(r["copy_outcome"] for r in rows)
    sc = defaultdict(lambda: [0, 0])
    for r in exact:
        sc[r["scaffold"]][0] += r["copy_outcome"] == "error"
        sc[r["scaffold"]][1] += 1
    lo, hi = cluster_intervals(list(sc.values()))
    return dict(selection=name, proposals=len(rows), parents=len({r["parent"] for r in rows}),
                distinct_proposed_children=len({r["child_smiles"] for r in rows}),
                reserved_parent_bucket=statuses["parent_bucket"], unmatched=statuses["unmatched"],
                stereo_mismatch=statuses["stereo_mismatch"],
                matched=statuses["matched_point"]+statuses["matched_censored"],
                distinct_matched_children=len({r["child_smiles"]
                                              for r in rows if r["status"].startswith("matched_")}),
                exact=len(exact), censored=statuses["matched_censored"], exact_errors=sum(r["copy_outcome"] == "error" for r in exact),
                exact_risk=sum(r["copy_outcome"] == "error" for r in exact) /
                len(exact) if exact else "",
                exact_scaffolds=len(sc), risk_scaffold_lo=lo, risk_scaffold_hi=hi,
                matched_definite_errors=outcomes["error"], matched_definite_within=outcomes["within"],
                matched_unresolved=outcomes["unresolved"])


def reveal():
    seal = json.loads((OUT/"proposal_seal.json").read_text())
    for name, expected in seal["sha256"].items():
        if hashlib.sha256((OUT/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Generator seal mismatch for {name}")
    registry = {r["identity"]: r for r in read(DEST/"endpoints.csv")}
    rows = []
    for p in read(OUT/"proposals.csv"):
        parent = registry[p["parent"]]
        assert parent_pool(parent["identity"]) and parent["qualifier"] == "="
        key = p["child"]
        target = registry.get(key)
        status = "parent_bucket" if parent_pool(key) else "unmatched"
        outcome = "unknown"
        target_sid = target_log = qualifier = exact_delta = ""
        if not parent_pool(key) and target is not None:
            if target["smiles"] != p["child_smiles"]:
                status = "stereo_mismatch"
            else:
                target_sid, target_log, qualifier = target["sid"], target["log_bound"], target["qualifier"]
                diff = float(target_log)-float(parent["log_bound"])
                if qualifier == "=":
                    status = "matched_point"
                    exact_delta = abs(diff)
                    outcome = "error" if exact_delta > 1 else "within"
                else:
                    status = "matched_censored"
                    definite_error = (qualifier == ">" and diff > 1) or (
                        qualifier == "<" and diff < -1)
                    outcome = "error" if definite_error else "unresolved"
        rows.append(dict(p, status=status, copy_outcome=outcome, parent_sid=parent["sid"],
                         parent_logs=parent["log_bound"], child_sid=target_sid,
                         child_log_bound=target_log, child_qualifier=qualifier, exact_abs_delta=exact_delta))
    assert len(rows) == seal["proposals"]
    save("lookups.csv", rows)
    results = [summarize("all", rows), summarize("similarity_ge_070", [r for r in rows if float(r["similarity"]) >= .7]),
               summarize("top_one", [r for r in rows if int(r["proposal_rank"]) == 1]),
               summarize("top_three", [r for r in rows if int(r["proposal_rank"]) <= 3])]
    save("summary.csv", results)
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "reveal"])
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    else:
        reveal()
