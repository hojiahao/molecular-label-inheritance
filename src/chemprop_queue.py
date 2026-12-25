"""ExpansionRx and Sanford-Burnham D-MPNN audit under the archived local-history requests.

From the repository root, Python 3.12:
    python src/chemprop_queue.py --check
    # On the GPU host, install a CUDA-compatible PyTorch wheel first.
    python -m pip install -r requirements-chemprop.txt
    python src/chemprop_queue.py --seed 17
    python src/chemprop_queue.py --seed 29
    python src/chemprop_queue.py --seed 41
    python src/chemprop_queue.py --summarize

Repeat the five chemprop_queue.py commands with --burnham after running
weighted_downstream.py for the numerical Sanford-Burnham cohort.

One invocation fits 1 or 2 properties x 5 folds x 3 policies using Chemprop's
BondMessagePassing, MeanAggregation and RegressionFFN. Use the same seed
per fold across policies. No validation-based epoch or seed selection.
The final CSV retains paired out-of-fold predictions in original log units.
MAE is reported for each seed, averaged over molecules, not over folds.
https://chemprop.readthedocs.io/en/latest/autoapi/chemprop/data/
"""

import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
import math
from random import Random
from statistics import fmean, pstdev, quantiles
from time import monotonic

from assay_triage import OUT, digest, read
from numeric_endpoints import burnham_readouts

ARCHIVE = OUT / "expansion_transfer"
MODES = ("measured", "copies", "weighted")
EPOCHS = 30
SEEDS = (17, 29, 41)
OUTPUT = OUT / "chemprop_queue"


def burnham_archive():
    """Reuse the exact five-fold local requests from weighted_downstream.py."""
    prop = "Sanford-Burnham"
    archive = OUT / "weighted_downstream" / f"{prop}-full-actions.csv.gz"
    schedule, panel = {}, {}
    with gzip.open(archive, "rt", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["method"] != "local_history":
                continue
            pair = (r["parent"], r["child"])
            if pair in panel and panel[pair]["local_history"] != r["local_history"]:
                raise ValueError("Risk changed across folds")
            panel[pair] = r
            schedule[int(r["fold"]), *pair] = r["action"]
    if len(panel) != 2437 or len(schedule) != len(panel) * 4:
        raise ValueError("Incomplete numerical Sanford-Burnham queue")
    ids = {key for pair in panel for key in pair}
    molecules = {r["identity"]: dict(r, value=r["log_bound"])
                 for r in burnham_readouts()
                 if r["identity"] in ids and r["qualifier"] == "="}
    if set(molecules) != ids:
        raise ValueError("Missing numerical measurement")
    for r in panel.values():
        r["scaffold"] = molecules[r["parent"]]["scaffold"]
    return prop, molecules, list(panel.values()), schedule


def load_archive(burnham):
    if burnham:
        yield burnham_archive()
        return
    hashes = json.loads((ARCHIVE / "audit.json").read_text())["outputs"]
    for name in ("endpoints.csv", "pairs.csv", "training_actions.csv"):
        if sha256((ARCHIVE / name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"ExpansionRx archive mismatch: {name}")
    endpoints = read(ARCHIVE / "endpoints.csv")
    pairs = read(ARCHIVE / "pairs.csv")
    actions = read(ARCHIVE / "training_actions.csv")
    for prop in ("KSOL", "LogD"):
        molecules = {r["identity"]: r for r in endpoints if r["property"] == prop}
        panel = [r for r in pairs if r["property"] == prop and r["partition"] == "test"]
        schedule = {(int(r["fold"]), r["parent"], r["child"]): r["action"]
                    for r in actions if r["method"] == "local_history" and r["property"] == prop}
        if len(schedule) != 4 * len(panel):
            raise ValueError(f"Incomplete queue for {prop}")
        yield prop, molecules, panel, schedule


def split(panel, schedule, molecules, fold):
    measured, copies, held = {}, {}, []
    for row in panel:
        parent, child = row["parent"], row["child"]
        scaffold = row["scaffold"]
        if any(molecules[key]["scaffold"] != scaffold for key in (parent, child)):
            raise ValueError("Mismatched scaffold")
        if int(digest("triage-downstream-v1", scaffold), 16) % 5 == fold:
            held.extend((parent, child))
            continue
        label = float(molecules[parent]["value"])
        measured[parent] = (label, 1.0)
        action = schedule[fold, parent, child]
        if action == "measure":
            measured[child] = (float(molecules[child]["value"]), 1.0)
        elif action == "copy":
            copies[child] = (label, 1.0 - float(row["local_history"]))
        elif action != "withhold":
            raise ValueError(action)
    n = len(panel) - len(held) // 2
    if len(measured) != n + n // 10 or len(copies) != 6 * n // 10 - n // 10:
        raise ValueError("Incorrect measurement or copy count")
    training_ids = measured.keys() | copies.keys()
    if training_ids.intersection(held) or measured.keys() & copies.keys():
        raise ValueError("Overlapping training and prediction roles")
    if not all(math.isfinite(y) and 0 < w <= 1 for y, w in [*measured.values(), *copies.values()]):
        raise ValueError("Invalid label or weight")
    return measured, copies, sorted(held)


def evaluation_loader(smiles, held):
    from chemprop import data

    test = data.MoleculeDataset([data.MoleculeDatapoint.from_smi(smiles[key]) for key in held])
    return data.build_dataloader(test, batch_size=64, shuffle=False, drop_last=False)


def fit(smiles, labels, held, center, scale, seed, evaluation=None):
    import numpy as np
    import torch
    from chemprop import data, models, nn

    torch.manual_seed(seed)
    train = data.MoleculeDataset([
        data.MoleculeDatapoint.from_smi(smiles[key], y=np.array([(y - center) / scale]), weight=w)
        for key, (y, w) in sorted(labels.items())
    ])
    train.cache = True
    batches = data.build_dataloader(train, batch_size=64, seed=seed, shuffle=True, drop_last=False)
    if evaluation is None:
        evaluation = evaluation_loader(smiles, held)
    model = models.MPNN(nn.BondMessagePassing(), nn.MeanAggregation(), nn.RegressionFFN()).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(EPOCHS):
        for batch in batches:
            batch.bmg.to("cuda")
            optimizer.zero_grad(set_to_none=True)
            residual = model(batch.bmg) - batch.Y.cuda()
            loss = (batch.w.cuda() * residual.square()).mean()
            loss.backward()
            optimizer.step()
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in evaluation:
            batch.bmg.to("cuda")
            predictions.extend((model(batch.bmg).flatten() * scale + center).cpu().tolist())
    if len(predictions) != len(held) or not all(map(math.isfinite, predictions)):
        raise ValueError("Invalid prediction vector")
    return predictions


def run(prop, molecules, panel, schedule, seed):
    smiles = {key: row["smiles"] for key, row in molecules.items()}
    scored = []
    for fold in range(5):
        measured, copies, held = split(panel, schedule, molecules, fold)
        # Fix both centering and scale across all three training conditions.
        observed = [y for y, _ in measured.values()]
        center, scale = fmean(observed), pstdev(observed)
        print(prop, fold, "measured", len(measured), "copies", len(copies), "held", len(held), flush=True)
        if seed is None:
            scored.extend(held)
            continue
        training = {
            "measured": measured,
            "copies": {**measured, **{k: (y, 1.) for k, (y, _) in copies.items()}},
            "weighted": {**measured, **copies},
        }
        predictions = {name: fit(smiles, labels, held, center, scale, seed + fold)
                       for name, labels in training.items()}
        for i, key in enumerate(held):
            scored.append(dict(property=prop, seed=seed, fold=fold, identity=key,
                               scaffold=molecules[key]["scaffold"], observed=float(molecules[key]["value"]),
                               **{name: predictions[name][i] for name in MODES}))
    keys = scored if seed is None else [r["identity"] for r in scored]
    if len(keys) != 2 * len(panel) or len(set(keys)) != len(keys):
        raise ValueError("Each endpoint must be tested exactly once")
    if seed is not None:
        print(prop, {m: fmean(abs(r[m] - r["observed"]) for r in scored) for m in MODES})
    return scored


def summarize(burnham, output):
    """Average absolute errors over seeds, then resample whole scaffolds."""
    truth = {}
    for prop, molecules, panel, schedule in load_archive(burnham):
        for fold in range(5):
            _, _, held = split(panel, schedule, molecules, fold)
            for key in held:
                truth[prop, key] = (fold, molecules[key]["scaffold"], float(molecules[key]["value"]))
    errors = defaultdict(list)
    for seed in SEEDS:
        path = output / f"seed-{seed}.csv"
        metadata = json.loads(path.with_suffix(".json").read_text())
        if (metadata["predictions_sha256"] != sha256(path.read_bytes()).hexdigest()
                or metadata["seed"] != seed or metadata["epochs"] != EPOCHS):
            raise ValueError(f"Invalid run metadata for {seed}")
        seen = set()
        for row in read(path):
            key = row["property"], row["identity"]
            observed = float(row["observed"])
            if (key in seen or int(row["seed"]) != seed
                    or truth[key] != (int(row["fold"]), row["scaffold"], observed)):
                raise ValueError(f"Mismatched predictions for {key} at {seed}")
            loss = [abs(float(row[arm]) - observed) for arm in MODES]
            if not all(map(math.isfinite, loss)):
                raise ValueError(f"Invalid prediction for {key} at {seed}")
            seen.add(key)
            errors[key].append(loss)
        if seen != set(truth):
            raise ValueError(f"Incomplete predictions for {seed}")

    results = []
    for prop in sorted({p for p, key in truth}):
        groups = defaultdict(list)
        for key, values in errors.items():
            if key[0] == prop:
                groups[truth[key][1]].append(tuple(map(fmean, zip(*values))))
        rows = [v for group in groups.values() for v in group]
        means = list(map(fmean, zip(*rows)))
        totals = [(len(v), *map(sum, zip(*v))) for v in groups.values()]
        rng = Random(20261225)
        draws = []
        for _ in range(10000):
            sample = rng.choices(totals, k=len(totals))
            size, *sums = map(sum, zip(*sample))
            draws.append([v / size for v in sums])
        for i, arm in enumerate(MODES):
            result = dict(property=prop, mode=arm, n=len(rows), scaffolds=len(groups), mae=means[i])
            for j, ref in enumerate(("measured", "copies")):
                cuts = quantiles((d[i] - d[j] for d in draws), n=40, method="inclusive")
                result["vs_" + ref] = means[i] - means[j]
                result[ref + "_lo"] = cuts[0]
                result[ref + "_hi"] = cuts[-1]
            results.append(result)
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Check inputs and all folds without ML dependencies.")
    mode.add_argument("--seed", type=int, choices=SEEDS)
    mode.add_argument("--summarize", action="store_true", help="Audit and combine all three seed files.")
    parser.add_argument("--burnham", action="store_true", help="Select the numerical Sanford-Burnham cohort.")
    args = parser.parse_args()
    output = OUTPUT / "burnham" if args.burnham else OUTPUT
    if args.summarize:
        summarize(args.burnham, output)
        return
    if args.check:
        for task in load_archive(args.burnham):
            run(*task, seed=None)
        return

    import torch

    if not torch.cuda.is_available():
        parser.error("CUDA is required for training. Use --check for the archive audit.")
    start = monotonic()
    rows = [row for task in load_archive(args.burnham) for row in run(*task, seed=args.seed)]
    output.mkdir(exist_ok=True, parents=True)
    dest = output / f"seed-{args.seed}.csv"
    temporary = dest.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(dest)
    metadata = dict(seed=args.seed, epochs=EPOCHS, seconds=monotonic() - start,
                    torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                    chemprop=version("chemprop"), rdkit=version("rdkit"), numpy=version("numpy"),
                    predictions_sha256=sha256(dest.read_bytes()).hexdigest())
    dest.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
