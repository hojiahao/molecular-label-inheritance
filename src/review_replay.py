"""Offline replay of the main decision counts and prediction errors, standard library only."""
import csv
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose

from assay_triage import ROOT, OUT, digest, read
from chemprop_queue import EPOCHS, MODES, SEEDS, load_archive, split


def checksum(file):
    with file.open("rb") as stream:
        h = sha256()
        for chunk in iter(lambda: stream.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs():
    manifest = ROOT / "SHA256SUMS"
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            expected, name = line.split("  ", 1)
            if checksum(ROOT / name) != expected:
                raise ValueError(f"Archive checksum mismatch for {name}")
    base = OUT / "expansion_transfer"
    record = json.loads((base / "audit.json").read_text())
    for group, folder in (("outputs", base), ("code", ROOT / "src")):
        for name, expected in record[group].items():
            if checksum(folder / name) != expected:
                raise ValueError(f"ExpansionRx audit mismatch for {name}")


def verify_decisions():
    trial = OUT / "assay_triage"
    totals = defaultdict(Counter)
    for row in read(trial / "decisions.csv"):
        key = row["property"], row["source"], row["budget_pct"], row["policy"]
        totals[key][row["action"] + "_" + row["outcome"]] += 1
    for row in read(trial / "summary.csv"):
        key = row["property"], row["source"], row["budget_pct"], row["policy"]
        counts = totals.pop(key)
        assert sum(counts.values()) == int(row["test"])
        for action in ("copy", "retest", "reject"):
            for result in ("within", "error", "unresolved"):
                column = action + "_" + result
                assert counts[column] == int(row[column])
    assert not totals
    base = OUT / "expansion_transfer"
    for row in read(base / "decisions.csv"):
        key = row["property"], row["budget"], row["method"]
        totals[key][row["action"]] += 1
        totals[key][row["action"] + "_errors"] += int(row["error"])
    for row in read(base / "budget.csv"):
        key = row["property"], row["budget"], row["method"]
        counts = totals.pop(key)
        assert counts["copy"] == int(row["copies"]) and counts["measure"] == int(row["measured"])
        assert counts["copy_errors"] == int(row["copy_errors"])
        assert counts["measure_errors"] == int(row["queue_errors"])
        if key[1] == "10" and key[2] in ("similarity", "local_history"):
            print(key[0], key[2], "errors/copies", counts["copy_errors"], "/", counts["copy"])
    assert not totals


def verify_risk():
    base = OUT / "calibrated_pairs"
    held = defaultdict(list)
    for row in read(base / "heldout.csv"):
        held[row["endpoint"]].append(row)
    risks = read(base / "risk.csv")
    for row in risks:
        cases = held[row["endpoint"]]
        assert len(cases) == int(row["n"])
        top = len(cases) * int(row["shortlist"]) // 100
        budget = len(cases) * int(row["measure"]) // 100
        # All saved scores point toward risk, so this column is negative similarity.
        eligible = sorted(cases, key=lambda r: (float(r["similarity"]), r["parent"], r["child"]))[:top]
        ordered = sorted(eligible, key=lambda r: (float(r[row["method"]]), r["parent"], r["child"]),
                         reverse=True)
        assert len(ordered[budget:]) == int(row["copies"])
        assert sum(int(r["error"]) for r in ordered[budget:]) == int(row["errors"])
    print("Recomputed calibrated rule / shortlist counts", len(risks))

    # Replay the predeclared tie order from calibration counts alone.
    rules = ("similarity", "local", "phys_lr", "pair_lr", "fusion_lr", "pair_lgb")
    choices = read(base / "calibration_queue.csv")
    assert len(choices) == len(held) == len({r["endpoint"] for r in choices})
    for choice in choices:
        method = max(rules, key=lambda name: int(choice[name]))
        assert method == choice["selected"]
        ref, = [r for r in risks if r["endpoint"] == choice["endpoint"] and r["method"] == method
                and r["shortlist"] == "60" and r["measure"] == "10"]
        assert int(ref["n"]) // 10 == int(choice["requests"])
        for field in ("calibration", "copies", "errors", "auc"):
            assert choice[field] == ref[field]
        print(choice["endpoint"], method, "errors/copies", choice["errors"], "/", choice["copies"])


def verify_weighted():
    base = OUT / "weighted_downstream"
    summaries = read(base / "summary.csv")
    for prop in ("KSOL", "LogD", "Sanford-Burnham"):
        errors = Counter()
        seen = set()
        with gzip.open(base / (prop + "-predictions.csv.gz"), "rt", newline="") as stream:
            for row in csv.DictReader(stream):
                sample = row["sample"]
                key = sample, row["identity"]
                assert key not in seen
                seen.add(key)
                assert int(row["fold"]) == int(digest("triage-downstream-v1", row["scaffold"]), 16) % 5
                for name, value in row.items():
                    if name.startswith(("ridge_cv_", "lightgbm_")):
                        errors[sample, name] += abs(float(value) - float(row["observed"]))
        for row in summaries:
            if row["property"] == prop:
                name = "_".join([row["model"], row["queue"], row["mode"]])
                count = sum(s == row["sample"] for s, _ in seen)
                assert count == int(row["n"])
                assert isclose(errors.pop((row["sample"], name)) / count, float(row["mae"]), abs_tol=1e-12)
        assert not errors
    print("Recomputed five-fold ridge and LightGBM MAEs", len(summaries))


def verify_message_passing(burnham):
    base = OUT / "chemprop_queue"
    if burnham:
        base = base / "burnham"
    truth = {}
    for prop, molecules, panel, schedule in load_archive(burnham):
        for j in range(5):
            _, _, held = split(panel, schedule, molecules, j)
            for key in held:
                assert (prop, key) not in truth
                truth[prop, key] = j, float(molecules[key]["value"])
    errors = Counter()
    for seed in SEEDS:
        path = base / f"seed-{seed}.csv"
        run = json.loads(path.with_suffix(".json").read_text())
        assert run["predictions_sha256"] == checksum(path)
        assert run["seed"] == seed and run["epochs"] == EPOCHS
        seen = set()
        for row in read(path):
            key = row["property"], row["identity"]
            assert key not in seen and int(row["seed"]) == seed
            seen.add(key)
            assert truth[key] == (int(row["fold"]), float(row["observed"]))
            for mode in MODES:
                errors[key[0], mode] += abs(float(row[mode]) - truth[key][1])
        assert seen == set(truth)
    for row in read(base / "summary.csv"):
        prop = row["property"]
        n = sum(k == prop for k, _ in truth)
        assert n == int(row["n"])
        mae = errors.pop((prop, row["mode"])) / (n * len(SEEDS))
        assert isclose(mae, float(row["mae"]), abs_tol=1e-12)
        print("D-MPNN", prop, row["mode"], round(mae, 6))
    assert not errors


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable all consistency checks.")
    verify_inputs()
    verify_decisions()
    verify_risk()
    verify_weighted()
    verify_message_passing(False)
    verify_message_passing(True)
    print("All replay checks passed.")
