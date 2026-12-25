"""Low-data D-MPNN regression with the same local requests as committee_curve.py.

Run --prepare with the weighted_downstream.py dependencies, --train on the
CUDA environment from requirements-chemprop.txt, then --summarize with NumPy.
All three arms reuse the same real measurements within each fold and size.
"""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
from statistics import fmean, pstdev
from time import monotonic

from assay_triage import OUT, digest, read
from chemprop_queue import EPOCHS, MODES, SEEDS, fit, load_archive, split

DEST = OUT / "chemprop_few"
PANELS = ("KSOL", "LogD", "Sanford-Burnham")
SIZES = (50, 100, 200)


def prepare():
    import numpy as np
    import weighted_downstream as w

    DEST.mkdir(exist_ok=True)
    records = []
    for prop in PANELS:
        panel, _, _ = w.panel(prop)
        ranked = sorted(panel, key=lambda r: digest("committee-training-v1", r["parent"]))
        for fold in range(5):
            eligible = [r for r in ranked if int(digest("triage-downstream-v1", r["scaffold"]), 16) % 5 != fold]
            for size in SIZES:
                train = eligible[:size]
                shortlist, orders = w.rank_orders(train)
                order = (shortlist, {"local_history": orders["local_history"]})
                _, copies, requests = next(w.route(np.ones(size, dtype=int), order, 10))
                for r, copy, measure in zip(train, copies, requests, strict=True):
                    action = "measure" if measure else "copy" if copy else "withhold"
                    records.append(dict(property=prop, sample=size, fold=fold, parent=r["parent"],
                                        child=r["child"], action=action))
        print(prop, "queue ready", flush=True)
    with (DEST / "actions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def partitions():
    actions = defaultdict(dict)
    for r in read(DEST / "actions.csv"):
        actions[r["property"], int(r["fold"]), int(r["sample"])][r["parent"], r["child"]] = r["action"]
    for burnham in (False, True):
        for prop, molecules, panel, _ in load_archive(burnham):
            smiles = {k: r["smiles"] for k, r in molecules.items()}
            ranked = sorted(panel, key=lambda r: digest("committee-training-v1", r["parent"]))
            for fold in range(5):
                held, eligible = [], []
                for r in ranked:
                    bucket = int(digest("triage-downstream-v1", r["scaffold"]), 16) % 5
                    (held if bucket == fold else eligible).append(r)
                data = {}
                for size in SIZES:
                    active = eligible[:size]
                    queue = actions[prop, fold, size]
                    if {(r["parent"], r["child"]) for r in active} != set(queue):
                        raise ValueError("The selected parents do not match the prescribed fold")
                    schedule = {(fold, *k): v for k, v in queue.items()}
                    measured, copies, test = split(active + held, schedule, molecules, fold)
                    data[size] = measured, copies
                yield prop, fold, molecules, smiles, data, test


def train():
    import torch
    from chemprop_queue import evaluation_loader

    manifest = dict(seeds=SEEDS, epochs=EPOCHS, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                    chemprop=version("chemprop"), rdkit=version("rdkit"),
                    actions_sha256=sha256((DEST / "actions.csv").read_bytes()).hexdigest(), folds=[])
    for prop, fold, molecules, smiles, data, held in partitions():
        start = monotonic()
        # Test inputs are identical for every arm, size and seed in this fold.
        evaluation = list(evaluation_loader(smiles, held))
        predictions = []
        for size, (measured, copies) in data.items():
            observations = [y for y, _ in measured.values()]
            center, scale = fmean(observations), pstdev(observations)
            arms = dict(measured=measured, copies={**measured, **{k: (y, 1.) for k, (y, _) in copies.items()}},
                        weighted={**measured, **copies})
            for seed in SEEDS:
                estimates = {arm: fit(smiles, labels, held, center, scale, seed + fold, evaluation)
                             for arm, labels in arms.items()}
                for i, k in enumerate(held):
                    predictions.append(dict(property=prop, fold=fold, sample=size, seed=seed, identity=k,
                                            observed=float(molecules[k]["value"]), scaffold=molecules[k]["scaffold"],
                                            **{arm: estimates[arm][i] for arm in MODES}))
            print(prop, fold, size, "done", round(monotonic() - start, 2), flush=True)
        path = DEST / f"{prop}-{fold}.csv.gz"
        with gzip.open(path, "wt", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(predictions[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(predictions)
        manifest["folds"].append(dict(property=prop, fold=fold, held=len(held), file=path.name,
                                     sha256=sha256(path.read_bytes()).hexdigest(), seconds=monotonic() - start))
        (DEST / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")


def summarize():
    import numpy as np

    meta = json.loads((DEST / "run.json").read_text())
    if (meta["actions_sha256"] != sha256((DEST / "actions.csv").read_bytes()).hexdigest()
            or meta["seeds"] != list(SEEDS) or meta["epochs"] != EPOCHS):
        raise ValueError("Queue or settings changed after model fitting")
    files = {(r["property"], r["fold"]): r for r in meta["folds"]}
    errors = defaultdict(dict)
    for prop, fold, molecules, _, _, held in partitions():
        info = files[prop, fold]
        path = DEST / info["file"]
        if info["sha256"] != sha256(path.read_bytes()).hexdigest() or info["held"] != len(held):
            raise ValueError(f"Fold checksum or size mismatch: {prop}, {fold}")
        expected = {(k, size, seed) for k in held for size in SIZES for seed in SEEDS}
        with gzip.open(path, "rt", newline="") as stream:
            for row in csv.DictReader(stream):
                k, size, seed = row["identity"], int(row["sample"]), int(row["seed"])
                expected.remove((k, size, seed))
                y = float(molecules[k]["value"])
                if (int(row["fold"]) != fold or row["property"] != prop
                        or row["scaffold"] != molecules[k]["scaffold"] or float(row["observed"]) != y):
                    raise ValueError("Incorrect held-out target or fold")
                errors[prop, k, row["scaffold"]][size, seed] = [abs(float(row[a]) - y) for a in MODES]
        if expected:
            raise ValueError("Missing held-out predictions")

    results = []
    for prop in PANELS:
        keys = sorted(k for k in errors if k[0] == prop)
        groups, index = np.unique([k[2] for k in keys], return_inverse=True)
        counts = np.bincount(index)
        # Average the absolute errors of the independent seeds, never the predictions.
        losses = np.array([[errors[k][size, seed] for size in SIZES for seed in SEEDS] for k in keys])
        losses = losses.reshape(len(keys), len(SIZES), len(SEEDS), len(MODES)).mean(axis=2)
        if not np.isfinite(losses).all():
            raise ValueError("Nonfinite test loss")
        means = losses.mean(axis=0)
        totals = np.column_stack([np.bincount(index, weights=x) for x in losses.reshape(len(keys), -1).T])
        rng = np.random.default_rng(20261225)
        draws = np.empty((10000, len(SIZES), len(MODES)))
        for start in range(0, len(draws), 128):
            stop = min(start + 128, len(draws))
            samples = rng.integers(len(groups), size=(stop - start, len(groups)))
            weights = np.array([np.bincount(ids, minlength=len(groups)) for ids in samples])
            rates = (weights @ totals) / (weights @ counts)[:, None]
            draws[start:stop] = rates.reshape(stop - start, len(SIZES), len(MODES))
        for i, size in enumerate(SIZES):
            for j, arm in enumerate(MODES):
                row = dict(property=prop, sample=size, mode=arm, n=len(keys), scaffolds=len(groups),
                           mae=means[i, j])
                for k, control in enumerate(("measured", "copies")):
                    low, high = np.quantile(draws[:, i, j] - draws[:, i, k], [.025, .975])
                    row.update({"vs_" + control: means[i, j] - means[i, k],
                                control + "_lo": low, control + "_hi": high})
                results.append(row)
            print(prop, size, means[i], flush=True)
    with (DEST / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group(required=True)
    for task in (prepare, train, summarize):
        choices.add_argument("--" + task.__name__, action="store_const", const=task, dest="task")
    parser.parse_args().task()
