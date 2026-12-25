"""ExpansionRx D-MPNN predictions after a finite-batch label audit.

Run --check before launching --train --endpoint KSOL --seed 17, repeating for
KSOL and LogD and seeds 17, 29 and 41. The six jobs write disjoint files.
Run --summarize after all six jobs complete. The audit stream is independent
of the model seed. Each held-out scaffold appears once per draw and seed.
"""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
from random import Random
from statistics import fmean, pstdev, quantiles
from time import monotonic

from assay_triage import OUT, digest, read
from chemprop_queue import EPOCHS, SEEDS, evaluation_loader, fit, load_archive
from finite_batch_audit import remaining_upper
from partial_release import release_size


DEST = OUT / "release_training"
ENDPOINTS = ("KSOL", "LogD")
MODES = ("measured", "core", "expanded", "all")
DRAWS = range(3)
FOLDS = range(5)
CEILING = 20


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def panels():
    """Use only the previously frozen calibration choice and its risk scores."""
    source = OUT / "calibrated_pairs"
    hashes = {
        "heldout.csv": "9290a83593d86de739fb202f90a7f4ddc67a1dee4953120f6c84fc61787ef594",
        "calibration_queue.csv": "39a42bafb3366afd038b4aba66a3645c32a15c96c147049d1a3b11333a9f4ebe",
    }
    for name, expected in hashes.items():
        if checksum(source / name) != expected:
            raise ValueError(f"Changed calibration archive: {name}")
    choice = {r["endpoint"]: r["selected"] for r in read(source / "calibration_queue.csv")}
    scores = read(source / "heldout.csv")
    for prop, molecules, original, _ in load_archive(False):
        method = choice[prop]
        indexed = {(r["parent"], r["child"]): r for r in scores if r["endpoint"] == prop}
        pairs = []
        for row in original:
            parent, child = row["parent"], row["child"]
            score = indexed.pop((parent, child))
            if any(molecules[k]["scaffold"] != row["scaffold"] for k in (parent, child)):
                raise ValueError("Scaffold disagrees with the archived pair")
            if score["scaffold"] != row["scaffold"] or not isfinite(float(score[method])):
                raise ValueError("Mismatched or missing calibration risk")
            pairs.append(dict(row, risk=float(score[method])))
        if indexed or len({r[k] for r in pairs for k in ("parent", "child")}) != 2 * len(pairs):
            raise ValueError("Incomplete or overlapping pair panel")
        yield prop, method, molecules, pairs


def split(pairs, fold):
    training, held = [], []
    for row in pairs:
        if int(digest("triage-downstream-v1", row["scaffold"]), 16) % 5 == fold:
            held.extend((row["parent"], row["child"]))
        else:
            training.append(row)
    return training, sorted(held)


def training_sets(prop, fold, draw, training, molecules):
    """Only the audit reads recipient errors. All four arms share the assays."""
    budget = len(training) // 10
    audits = budget // 2
    shortlist = sorted(training, key=lambda r: (-float(r["similarity"]), r["parent"], r["child"]))
    shortlist = shortlist[:6 * len(training) // 10]
    ranked = sorted(shortlist, key=lambda r: (r["risk"], r["parent"], r["child"]))
    copies = len(shortlist) - budget
    core = copies // 2
    pool = ranked[:core + audits]
    fringe = ranked[core + audits:copies + audits]
    targeted = ranked[copies + audits:]
    audit_seed = digest("release-training-v1", prop, str(fold), str(draw))
    sample = Random(audit_seed).sample(pool, audits)
    sampled = {r["child"] for r in sample}
    retained = [r for r in pool if r["child"] not in sampled]
    observed = sum(int(r["error"]) for r in sample)
    upper = remaining_upper(len(pool), audits, observed)
    issued = release_size(core, len(fringe), upper, CEILING)
    counts = dict(measured=0, core=core if issued else 0, expanded=issued, all=copies)

    measured = {r["parent"]: (float(molecules[r["parent"]]["value"]), 1.) for r in training}
    for row in targeted + sample:
        child = row["child"]
        measured[child] = (float(molecules[child]["value"]), 1.)
    candidates = retained + fringe
    if len(measured) != len(training) + budget or len(retained) != core or len(candidates) != copies:
        raise ValueError("Incorrect assay count or copy pool")
    labels = {}
    for mode, n in counts.items():
        added = {r["child"]: measured[r["parent"]] for r in candidates[:n]}
        if len(added) != n or measured.keys() & added.keys():
            raise ValueError("Duplicate or already measured copy")
        labels[mode] = {**measured, **added}
    info = dict(endpoint=prop, fold=fold, draw=draw, audit_seed=audit_seed,
                parents=len(training), requests=budget, targeted=budget - audits, audits=audits,
                observed_errors=observed, upper_count=upper, ceiling_pct=CEILING, copies=counts,
                audit_ids=sorted(sampled), targeted_ids=sorted(r["child"] for r in targeted),
                copy_order=[r["child"] for r in candidates])
    return labels, info


def paths(prop, seed, fold, draw):
    prefix = DEST / f"{prop}-seed{seed}-fold{fold}-draw{draw}"
    return prefix.with_suffix(".csv.gz"), prefix.with_suffix(".json")


def predict(arms, smiles, held, seed, evaluation):
    observed = [y for y, _ in arms["measured"].values()]
    center, scale = fmean(observed), pstdev(observed)
    estimates = {}
    # Identical nested prefixes are the same training condition on deferral.
    fitted = {}
    for mode, labels in arms.items():
        if labels.keys() & set(held):
            raise ValueError("Held-out identity used in fitting")
        if len(labels) not in fitted:
            fitted[len(labels)] = fit(smiles, labels, held, center, scale, seed, evaluation)
        estimates[mode] = fitted[len(labels)]
    return estimates, len(fitted)


def validated(path, metadata, expected):
    info = json.loads(metadata.read_text())
    if any(info[k] != v for k, v in expected.items()) or info["sha256"] != checksum(path):
        raise ValueError(f"Inconsistent predictions or audit allocation: {path}")
    return info


def write_result(path, metadata, rows, info):
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    info["sha256"] = checksum(path)
    temporary = metadata.with_suffix(".tmp")
    temporary.write_text(json.dumps(info, indent=2) + "\n")
    temporary.replace(metadata)


def train(endpoint, seed):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    hardware = dict(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, torch=torch.__version__,
                    chemprop=version("chemprop"), rdkit=version("rdkit"), numpy=version("numpy"))
    print(endpoint, seed, hardware, flush=True)
    DEST.mkdir(parents=True, exist_ok=True)
    for prop, method, molecules, pairs in panels():
        if prop != endpoint:
            continue
        smiles = {k: r["smiles"] for k, r in molecules.items()}
        for fold in FOLDS:
            training, held = split(pairs, fold)
            evaluation = list(evaluation_loader(smiles, held))
            for draw in DRAWS:
                start = monotonic()
                path, metadata = paths(prop, seed, fold, draw)
                arms, info = training_sets(prop, fold, draw, training, molecules)
                info.update(method=method, seed=seed, fit_seed=seed + fold, epochs=EPOCHS, held=len(held))
                if metadata.exists():
                    validated(path, metadata, info)
                    print(path.name, "verified, skipping", flush=True)
                    continue
                estimates, fits = predict(arms, smiles, held, seed + fold, evaluation)
                rows = [dict(endpoint=prop, seed=seed, fold=fold, draw=draw, identity=k,
                             scaffold=molecules[k]["scaffold"], observed=float(molecules[k]["value"]),
                             **{mode: estimates[mode][i] for mode in MODES}) for i, k in enumerate(held)]
                mae = {m: fmean(abs(r[m] - r["observed"]) for r in rows) for m in MODES}
                info.update(hardware, fits=fits, seconds=monotonic() - start, mae=mae)
                write_result(path, metadata, rows, info)
                print(path.name, "fits", fits, "copies", info["copies"], "mae", mae,
                      "seconds", round(info["seconds"], 2), flush=True)


def check():
    for prop, method, molecules, pairs in panels():
        tests = set()
        fits = 0
        for fold in FOLDS:
            training, held = split(pairs, fold)
            if tests.intersection(held):
                raise ValueError("Repeated test molecule")
            tests.update(held)
            for draw in DRAWS:
                arms, info = training_sets(prop, fold, draw, training, molecules)
                if set(held).intersection(arms["all"]):
                    raise ValueError("Held-out molecule in training")
                fits += len(set(info["copies"].values()))
                print(prop, method, fold, draw, info["requests"], info["copies"])
        if len(tests) != 2 * len(pairs):
            raise ValueError("Incomplete test population")
        print(prop, "molecules", len(tests), "distinct fits across seeds", fits * len(SEEDS))


def losses(prop, method, molecules, pairs):
    """Check every held-out ID and reconstruct the allocation before scoring."""
    grouped = defaultdict(list)
    releases = []
    sessions = []
    for fold in FOLDS:
        training, held = split(pairs, fold)
        errors_by_child = {r["child"]: int(r["error"]) for r in training}
        for draw in DRAWS:
            arms, design = training_sets(prop, fold, draw, training, molecules)
            # Score the frozen order retrospectively, once per audit, not once per seed.
            released = {}
            for mode, n in design["copies"].items():
                mistakes = sum(errors_by_child[k] for k in design["copy_order"][:n])
                released[mode] = n, mistakes
            releases.append(released)
            for seed in SEEDS:
                path, metadata = paths(prop, seed, fold, draw)
                expected = dict(design, method=method, seed=seed, fit_seed=seed + fold, epochs=EPOCHS,
                                held=len(held), fits=len(set(design["copies"].values())))
                info = validated(path, metadata, expected)
                errors = []
                with gzip.open(path, "rt", newline="") as stream:
                    for row, k in zip(csv.DictReader(stream), held, strict=True):
                        truth = float(molecules[k]["value"])
                        if (row["identity"] != k or row["endpoint"] != prop or
                                row["scaffold"] != molecules[k]["scaffold"] or
                                (int(row["fold"]), int(row["seed"]), int(row["draw"])) != (fold, seed, draw)
                                or float(row["observed"]) != truth):
                            raise ValueError(f"Unexpected test identity, target or run in {path}")
                        values = [float(row[m]) for m in MODES]
                        if not all(map(isfinite, values)):
                            raise ValueError(f"Nonfinite prediction in {path}")
                        for i in range(1, len(MODES)):
                            if len(arms[MODES[i]]) == len(arms[MODES[i-1]]) and values[i] != values[i-1]:
                                raise ValueError(f"Identical training sets gave different predictions in {path}")
                        error = tuple(abs(v - truth) for v in values)
                        errors.append(error)
                        grouped[k].append(error)
                mae = dict(zip(MODES, map(fmean, zip(*errors)), strict=True))
                if mae != info["mae"]:
                    raise ValueError(f"Reported MAE does not match the predictions in {path}")
                sessions.append(dict(endpoint=prop, fold=fold, draw=draw, seed=seed, held=len(held),
                                     requests=info["requests"], audits=info["audits"], fits=info["fits"],
                                     audit_errors=info["observed_errors"], upper=info["upper_count"],
                                     **{m + "_copies": n for m, n in design["copies"].items()}, **mae))
    if len(grouped) != 2 * len(pairs) or any(len(x) != len(DRAWS) * len(SEEDS) for x in grouped.values()):
        raise ValueError("Incomplete out-of-fold predictions")
    return grouped, releases, sessions


def contrasts(prop, grouped, molecules, releases):
    """Paired 95% scaffold intervals conditional on the fitted models and audit draws."""
    groups = defaultdict(list)
    for identity, repeats in sorted(grouped.items()):
        # Average errors, not predictions. Repeated seeds/draws are not new molecules.
        groups[molecules[identity]["scaffold"]].append(tuple(map(fmean, zip(*repeats))))
    totals = [(len(records), *map(sum, zip(*records))) for records in groups.values()]
    means = [v / len(grouped) for v in list(map(sum, zip(*totals)))[1:]]
    rng = Random(20261225)
    draws = []
    for _ in range(10000):
        sample = rng.choices(totals, k=len(totals))
        count, *sums = map(sum, zip(*sample))
        draws.append([v / count for v in sums])
    for i, mode in enumerate(MODES):
        counts = [batch[mode] for batch in releases]
        row = dict(endpoint=prop, mode=mode, molecules=len(grouped), scaffolds=len(groups),
                   audit_draws=len(counts), nonempty=sum(n > 0 for n, _ in counts),
                   mean_copies=fmean(n for n, _ in counts), copies=sum(n for n, _ in counts),
                   errors=sum(e for _, e in counts), breaches=sum(100 * e > CEILING * n for n, e in counts),
                   mae=means[i])
        for ref in ("measured", "core", "all"):
            j = MODES.index(ref)
            cuts = quantiles((d[i] - d[j] for d in draws), n=40, method="inclusive")
            row.update({"vs_" + ref: means[i] - means[j], ref + "_lo": cuts[0], ref + "_hi": cuts[-1]})
        yield row


def summarize():
    all_sessions, results = [], []
    for prop, method, molecules, pairs in panels():
        grouped, releases, sessions = losses(prop, method, molecules, pairs)
        all_sessions.extend(sessions)
        results.extend(contrasts(prop, grouped, molecules, releases))
    for file, rows in (("runs.csv", all_sessions), ("summary.csv", results)):
        path = DEST / file
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    print((DEST / "summary.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--endpoint", choices=ENDPOINTS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.train:
        if args.endpoint is None or args.seed is None:
            parser.error("--train needs --endpoint and --seed")
        train(args.endpoint, args.seed)
    elif args.summarize:
        summarize()
    else:
        check()
