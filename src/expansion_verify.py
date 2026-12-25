"""Audit all independent-panel decisions against the original three-way selector."""
from collections import Counter, defaultdict
from decimal import Decimal
from math import isclose, log10
import json

from assay_triage import Features, History, OUT, assign_actions, digest, features, read
from expansion_budget import METHODS
from expansion_extract import EXTRACT
from expansion_panel import DEST, PROPERTIES, checksum
from expansion_prediction import REGRESSORS, STRATEGIES


def verify(prop, prior, endpoints, source):
    split = defaultdict(list)
    truth = {}
    duplicate_ids = set()
    for row in read(DEST / "pairs.csv"):
        if row["property"] != prop:
            continue
        a, b = row["parent"], row["child"]
        assert a < b and a not in duplicate_ids and b not in duplicate_ids
        duplicate_ids.update((a, b))
        assert endpoints[a]["scaffold"] == endpoints[b]["scaffold"] == row["scaffold"]
        m, n = (Decimal(source[endpoints[k]["record"]][prop]) for k in (a, b))
        for k, v in ((a, m), (b, n)):
            expected = log10(float(v)) - 6 if prop == "KSOL" else float(v)
            assert float(endpoints[k]["value"]) == expected
        outcome = (m > n * 10 or n > m * 10) if prop == "KSOL" else abs(m - n) > 1
        assert outcome == int(row["error"])
        pair = Features(a, b, row["scaffold"], float(row["similarity"]), (row["fragment1"], row["fragment2"]))
        split[row["partition"]].append(pair)
        truth[pair] = int(outcome)
    testing = split["test"]
    local = History([(p, truth[p]) for p in split["calibration"]])
    assert {p.scaffold for p in testing}.isdisjoint(p.scaffold for p in split["calibration"])
    checks = Counter()
    for filename in ("decisions.csv", "training_actions.csv"):
        partition = defaultdict(dict)
        for row in read(DEST / filename):
            if row["property"] == prop:
                key = row["parent"], row["child"]
                group = partition[int(row.get("budget", 10)), row["method"], int(row.get("fold", -1))]
                assert key not in group
                group[key] = row["action"]
        assert len(partition) == len(METHODS) * (5 if filename.startswith("training") else 3)
        for (budget, method, fold), original in partition.items():
            subset = [p for p in testing if int(digest("triage-downstream-v1", p.scaffold), 16) % 5 != fold]
            assigned, scores = assign_actions(subset, prior, local, method, budget)
            mapping = {"retest": "measure", "reject": "withhold", "copy": "copy"}
            actual = {(p.parent, p.child): mapping[action] for action, pairs in assigned.items() for p in pairs}
            assert actual == original
            checks[filename] += len(actual)
            if fold == -1:
                summary, = [r for r in read(DEST / "budget.csv") if r["property"] == prop
                            and r["method"] == method and int(r["budget"]) == budget]
                assert int(summary["copy_errors"]) == sum(truth[p] for p in assigned["copy"])
                assert int(summary["queue_errors"]) == sum(truth[p] for p in assigned["retest"])
    required = {k for p in testing for k in (p.parent, p.child)}
    for model in REGRESSORS:
        predictions = [r for r in read(DEST / "predictions.csv") if r["property"] == prop and r["model"] == model]
        assert len(predictions) == len(required) and {r["identity"] for r in predictions} == required
        for r in predictions:
            assert r["observed"] == endpoints[r["identity"]]["value"]
            assert int(r["fold"]) == int(digest("triage-downstream-v1", r["scaffold"]), 16) % 5
        for strategy in STRATEGIES:
            row, = [r for r in read(DEST / "downstream.csv") if r["property"] == prop
                    and r["model"] == model and r["strategy"] == strategy]
            mae = sum(abs(float(r[strategy]) - float(r["observed"])) for r in predictions) / len(required)
            assert isclose(mae, float(row["mae"]), abs_tol=1e-12)
            checks["predictions"] += len(required)
    return checks


def main():
    source = {r["Molecule Name"]: r for r in read(EXTRACT)}
    all_endpoints = read(DEST / "endpoints.csv")
    identities = {r["identity"] for r in all_endpoints}
    scaffolds = {r["scaffold"] for r in all_endpoints}
    prior = History([(features(r), int(r["error_gt_1"])) for r in read(OUT / "pairs.csv")
                     if r["split"] == "dev" and r["scaffold"] not in scaffolds
                     and r["parent"] not in identities and r["child"] not in identities])
    audit = {}
    for prop in PROPERTIES:
        endpoints = {r["identity"]: r for r in all_endpoints if r["property"] == prop}
        audit[prop] = verify(prop, prior, endpoints, source)
    audit["outputs"] = {p.name: checksum(p) for p in sorted(DEST.glob("*.csv"))}
    audit["code"] = {p.name: checksum(p) for p in sorted(EXTRACT.parents[2].joinpath("src").glob("*.py"))
                     if p.name.startswith("expansion_") or p.name in ("assay_triage.py", "chemistry.py")}
    (DEST / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print({p: audit[p] for p in PROPERTIES})


if __name__ == "__main__":
    main()
