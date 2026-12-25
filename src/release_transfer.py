"""Freeze, then evaluate allocation policies on two external solubility panels."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import io
from math import isfinite

from adaptive_audit import candidate_designs
from assay_triage import OUT, ROOT, digest, read
from partial_release import exact_yield

DEST = OUT / "independent_release"
LOCKED = ("rankings.csv", "allocations.csv", "decisions.csv")


def sb_pairs(splits, old):
    exact = {tuple(sorted([r["parent"], r["child"]])): r
             for r in read(OUT / "source_extension/pairs.csv")}
    blocked = {r[k] for r in old for k in ("parent", "child")}
    scaffolds = {r["scaffold"] for r in old}
    for r in splits:
        if r["source"] != "Sanford-Burnham":
            continue
        key = r["parent"], r["child"]
        if key not in exact or blocked.intersection(key) or r["scaffold"] in scaffolds:
            continue
        pair = exact[key]
        if (r["scaffold"] != pair["scaffold"] or r["outcome"] not in ("within", "error")
                or int(pair["error_gt_1"]) != int(r["outcome"] == "error")):
            raise ValueError("The quantitative and censoring ledgers disagree")
        identity = {pair[k]: pair[k + "_smiles"] for k in ("parent", "child")}
        batch = "SB-" + str(1 + int(digest("release-batch-v1", r["scaffold"]), 16) % 3)
        yield dict(source="SB", batch="calibration" if r["partition"] == "calibrate" else batch,
                   parent=key[0], child=key[1], scaffold=r["scaffold"], error=pair["error_gt_1"],
                   similarity=pair["similarity"], parent_smiles=identity[key[0]], child_smiles=identity[key[1]])


def cohorts():
    splits = read(OUT / "assay_triage/split.csv")
    old = read(OUT / "expansion_transfer/pairs.csv")
    old += [r for r in splits if r["source"] == "AstraZeneca"]
    rows = list(sb_pairs(splits, old))
    for r in read(DEST / "pairs.csv"):
        if r["partition"] not in ("calibration", "test"):
            raise ValueError("Unrecognized partition")
        batch = "ChEMBL" if r["partition"] == "test" else "calibration"
        rows.append(dict(r, source="ChEMBL", batch=batch))
    ids = {r[k] for r in old for k in ("parent", "child")}
    scopes = {r["scaffold"]: ("earlier", "excluded") for r in old}
    for r in rows:
        scope = r["source"], r["batch"]
        if scopes.setdefault(r["scaffold"], scope) != scope:
            raise ValueError("Scaffold shared across panels or partitions")
        for key in ("parent", "child"):
            if r[key] in ids:
                raise ValueError("Endpoint overlap")
            ids.add(r[key])
    return rows


def predictions(rows):
    import numpy as np
    from scipy.sparse import csr_matrix, hstack
    from sklearn.preprocessing import StandardScaler
    from calibrated_pairs import pair_boost, pair_features, panel

    train, test, smiles = panel("KSOL")
    if len(train) != 596:
        raise ValueError("ExpansionRx calibration split changed")
    for r in rows:
        for key in ("parent", "child"):
            smiles[r[key]] = r[key + "_smiles"]
    raw, bits = pair_features(train + test + rows, smiles)
    scaled = StandardScaler().fit(raw[:len(train)]).transform(raw)
    features = hstack([csr_matrix(scaled), bits], format="csr")
    scores = pair_boost(features, np.array([int(r["error"]) for r in train]))
    archived = {(r["parent"], r["child"]): float(r["pair_lgb"])
                for r in read(OUT / "calibrated_pairs/heldout.csv") if r["endpoint"] == "KSOL"}
    np.testing.assert_allclose(scores[:len(test)], [archived[r["parent"], r["child"]] for r in test],
                               rtol=1e-10, atol=1e-12)
    return scores[len(test):]


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.10f}" if isinstance(v, float) else v for k, v in row.items()})
    return stream.getvalue().encode()


def save(name, rows, check):
    path = DEST / name
    contents = csv_bytes(rows)
    if check:
        if path.read_bytes() != contents:
            raise ValueError("Reproduction mismatch in " + name)
    else:
        path.write_bytes(contents)


def key(row):
    return row["parent"], row["child"]


def shortlist(group):
    kept = sorted(group, key=lambda r: (-float(r["similarity"]), key(r)))[:len(group)*6//10]
    return sorted(kept, key=lambda r: (float(r["risk"]), key(r)))


def plan(rows, ranked):
    calibration = {key(r): int(r["error"]) for r in rows if r["batch"] == "calibration"}
    groups = defaultdict(list)
    if len(rows) != len(ranked):
        raise ValueError("Missing predictions")
    for r, s in zip(rows, ranked):
        if any(s[k] != r[k] for k in ("source", "batch", "parent", "child", "scaffold", "similarity")):
            raise ValueError("Risk scores do not match the cohort")
        if not isfinite(float(s["risk"])) or not 0 <= float(s["risk"]) <= 1:
            raise ValueError("Invalid score")
        groups[s["source"], s["batch"]].append(s)
    results, decisions = [], []
    for (source, batch), group in sorted(groups.items()):
        if batch == "calibration":
            continue
        cal = groups[source, "calibration"]
        history = [(s["scaffold"], calibration[key(s)]) for s in shortlist(cal)]
        budget = len(group) // 10
        copies = len(group)*6//10 - budget
        for ceiling in (10, 20, 30):
            options = candidate_designs([history], copies, budget, ceiling)
            winner = max(options, key=lambda row: row["predicted_copies"])
            for opt in options:
                result = dict(batch=batch, n=len(group), calibration=len(cal), budget=budget,
                              max_copies=copies, selected=int(opt is winner), **opt)
                results.append(result)
                if opt is winner:
                    decisions.append(result)
    return groups, results, decisions


def lock():
    files = [ROOT / "protocol/release_transfer.md", ROOT / "protocol/independent_chembl.md"]
    files += [DEST / name for name in LOCKED]
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n" for p in files)


def evaluate(groups, plans, rows):
    truth = {key(r): int(r["error"]) for r in rows if r["batch"] != "calibration"}
    batches = {batch: [truth[key(s)] for s in shortlist(group)]
               for (_, batch), group in groups.items() if batch != "calibration"}
    for design in plans:
        errors = batches[design["batch"]]
        core, audits = design["core"], design["audits"]
        end = design["max_copies"] + audits
        pool_errors = sum(errors[:core+audits])
        exact = exact_yield(core, audits, pool_errors, errors[core+audits:end], design["ceiling_pct"])
        caught = sum(errors[end:]) + audits * pool_errors / (core + audits)
        yield dict(design, pool_errors=pool_errors, expected_caught=caught, **exact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score", "check"))
    args = parser.parse_args()
    rows = cohorts()
    if args.stage == "freeze":
        fields = ("source", "batch", "parent", "child", "scaffold", "similarity")
        ranked = [dict({k: r[k] for k in fields}, risk=f"{risk:.12g}")
                  for r, risk in zip(rows, predictions(rows), strict=True)]
    else:
        ranked = read(DEST / LOCKED[0])
    groups, plans, decisions = plan(rows, ranked)
    for name, records in zip(LOCKED, (ranked, plans, decisions)):
        save(name, records, args.stage != "freeze")
    manifest = DEST / "frozen.sha256"
    if args.stage == "freeze":
        manifest.write_text(lock())
        print(lock())
        return
    if manifest.read_text() != lock():
        raise ValueError("Protocol or locked decisions have changed")
    scored = list(evaluate(groups, plans, rows))
    save("yields.csv", scored, args.stage == "check")
    print(len(scored), "allocations, minimum coverage", min(r["coverage"] for r in scored))
    for r in scored:
        if r["ceiling_pct"] == 20 and (r["selected"] or r["audit_pct"] == 50):
            print(r["batch"], r["n"], r["core_pct"], r["audit_pct"], r["selected"],
                  round(r["expected_copies"], 3), round(r["unsafe_release_probability"], 5))


if __name__ == "__main__":
    main()
