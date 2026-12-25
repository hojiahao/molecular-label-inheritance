"""Direct pair-D-MPNN classifier audit of the four fixed calibration splits.

Run at repository root in order:
    python src/chemprop_pair_risk.py --prepare
    python src/chemprop_pair_risk.py --train
    python src/chemprop_pair_risk.py --score
Only --train requires a CUDA-enabled PyTorch and requirements-chemprop.txt.
--prepare uses the environment of calibrated_pairs.py and masks all test
labels. --score replays held-out predictions and needs NumPy only.
"""
import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from time import monotonic

from assay_triage import OUT, read

ENDPOINTS = ("KSOL", "LogD", "AZ-solubility", "AZ-logD")
SEEDS = (17, 29, 41)
EPOCHS = 30
BATCH = 64
DEST = OUT / "chemprop_pair_risk"


def write(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def prepare():
    from calibrated_pairs import panel

    records = []
    for name in ENDPOINTS:
        train, test, smiles = panel(name)
        for part, pairs in (("train", train), ("test", test)):
            for r in pairs:
                records.append(dict(endpoint=name, split=part, parent=r["parent"], child=r["child"],
                                    parent_smiles=smiles[r["parent"]], child_smiles=smiles[r["child"]],
                                    scaffold=r["scaffold"], label=r["error"] if part == "train" else ""))
        print(name, len(train), len(test), flush=True)
    DEST.mkdir(exist_ok=True)
    write(DEST / "inputs.csv", records)


def train():
    import torch
    from chemprop import data, nn

    source = DEST / "inputs.csv"
    records = read(source)
    predictions = []
    metadata = dict(seeds=SEEDS, epochs=EPOCHS, pairs_per_batch=BATCH, lr=0.001,
                    device=torch.cuda.get_device_name(), torch=torch.__version__,
                    chemprop=version("chemprop"), rdkit=version("rdkit"),
                    input_sha256=sha256(source.read_bytes()).hexdigest(), fits=[])
    for name in ENDPOINTS:
        rows = [r for r in records if r["endpoint"] == name]
        fit = [r for r in rows if r["split"] == "train"]
        test = [r for r in rows if r["split"] == "test"]
        if not fit or not test or any(r["label"] for r in test):
            raise ValueError("Missing partition or unmasked test label")
        if {r["scaffold"] for r in fit} & {r["scaffold"] for r in test}:
            raise ValueError("Overlapping training and test scaffolds")
        dataset = data.MoleculeDataset([
            data.MoleculeDatapoint.from_smi(r[key])
            for r in fit + test for key in ("parent_smiles", "child_smiles")
        ])
        dataset.cache = True
        target = torch.tensor([float(r["label"]) for r in fit], device="cuda")
        panel = [{k: r[k] for k in ("endpoint", "parent", "child", "scaffold")} for r in test]
        for seed in SEEDS:
            start = monotonic()
            torch.manual_seed(seed)
            encoder = nn.BondMessagePassing().cuda()
            pool = nn.MeanAggregation().cuda()
            head = torch.nn.Sequential(
                torch.nn.Linear(2 * encoder.output_dim, 300),
                torch.nn.ReLU(),
                torch.nn.Linear(300, 1),
            ).cuda()
            optimizer = torch.optim.Adam([*encoder.parameters(), *head.parameters()], lr=0.001)

            def logits(indices):
                graphs = data.collate_batch([dataset[2*i+j] for i in indices for j in (0, 1)]).bmg
                graphs.to("cuda")
                vectors = pool(encoder(graphs), graphs.batch)
                left, right = vectors[::2], vectors[1::2]
                symmetric = torch.cat([(left + right) / 2, (left - right).abs()], dim=1)
                return head(symmetric).flatten()

            for _ in range(EPOCHS):
                order = torch.randperm(len(fit)).tolist()
                for pos in range(0, len(order), BATCH):
                    ids = order[pos:pos + BATCH]
                    optimizer.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits(ids), target[ids])
                    loss.backward()
                    optimizer.step()
            encoder.eval()
            head.eval()
            with torch.no_grad():
                held = range(len(fit), len(fit) + len(test))
                p = torch.cat([logits(held[j:j + BATCH]).sigmoid() for j in range(0, len(test), BATCH)])
                if not torch.isfinite(p).all():
                    raise ValueError("Nonfinite prediction")
                for r, probability in zip(panel, p.tolist(), strict=True):
                    r[f"seed_{seed}"] = probability
            info = dict(endpoint=name, seed=seed, calibration=len(fit), test=len(test),
                        seconds=round(monotonic() - start, 3))
            print(info, flush=True)
            metadata["fits"].append(info)
        predictions.extend(panel)
        path = DEST / "predictions.csv"
        write(path, predictions)
        metadata["predictions_sha256"] = sha256(path.read_bytes()).hexdigest()
        (DEST / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


def evaluate(rows, seed_scores):
    import numpy as np

    def prefix(weights, order, slots):
        # A resampled scaffold can repeat. Split a tied group at the integer budget.
        ranked = weights[order]
        before = np.cumsum(ranked) - ranked
        counts = np.zeros_like(weights)
        counts[order] = np.minimum(ranked, np.maximum(slots - before, 0))
        return counts

    n = len(rows)
    labels = np.array([int(r["error"]) for r in rows])
    scores = dict(local=np.array([float(r["local"]) for r in rows]), **seed_scores)
    scores["ensemble"] = np.mean(list(seed_scores.values()), axis=0)
    # heldout.csv stores negative Tanimoto similarity as a risk score.
    shortlist = np.array(sorted(range(n), key=lambda j: (
        float(rows[j]["similarity"]), rows[j]["parent"], rows[j]["child"])))
    ranking = [np.array(sorted(range(n), key=lambda j: (
        values[j], rows[j]["parent"], rows[j]["child"]), reverse=True))
        for values in scores.values()]
    ties = [np.unique(values, return_inverse=True)[1] for values in scores.values()]
    groups, inverse = np.unique([r["scaffold"] for r in rows], return_inverse=True)
    rng = np.random.default_rng(20261225)
    rates = np.empty((2001, len(scores)))
    aucs = np.full_like(rates, np.nan)
    actions = {}
    for draw in range(len(rates)):
        if draw:
            sample = rng.integers(len(groups), size=len(groups))
            weights = np.bincount(sample, minlength=len(groups))[inverse]
        else:
            weights = np.ones(n, dtype=int)
        total = int(weights.sum())
        kept = prefix(weights, shortlist, total * 6 // 10)
        positives = labels * weights
        p = positives.sum()
        for j, name in enumerate(scores):
            measured = prefix(kept, ranking[j], total // 10)
            copied = kept - measured
            rates[draw, j] = (copied @ labels) / copied.sum()
            if 0 < p < total:
                counts = np.bincount(ties[j], weights=weights)
                midpoint = np.cumsum(counts) - counts / 2
                aucs[draw, j] = (positives @ midpoint[ties[j]] - p*p/2) / (p * (total-p))
            if not draw:
                actions[name] = np.where(measured, "measure", np.where(copied, "copy", "withhold"))

    def interval(values):
        return np.nanquantile(values[1:], [0.025, 0.975])

    copies = n * 6 // 10 - n // 10
    summary = []
    for j, name in enumerate(scores):
        diff = rates[:, j] - rates[:, 0]
        delta_auc = aucs[:, j] - aucs[:, 0]
        lo, hi = interval(diff)
        auc_lo, auc_hi = interval(aucs[:, j])
        diff_lo, diff_hi = interval(delta_auc)
        summary.append(dict(endpoint=rows[0]["endpoint"], method=name, n=n, scaffolds=len(groups),
                            measured=n // 10, copies=copies, errors=round(rates[0, j] * copies),
                            rate=rates[0, j], delta_vs_local=diff[0], lower=lo, upper=hi,
                            auc=aucs[0, j], auc_lower=auc_lo, auc_upper=auc_hi,
                            delta_auc=delta_auc[0], delta_auc_lower=diff_lo, delta_auc_upper=diff_hi,
                            auc_draws=np.isfinite(aucs[1:, j]).sum()))
    detail = []
    for j, r in enumerate(rows):
        detail.append(dict(endpoint=r["endpoint"], parent=r["parent"], child=r["child"],
                           scaffold=r["scaffold"], error=r["error"], similarity=-float(r["similarity"]),
                           **{k: v[j] for k, v in scores.items()},
                           **{k + "_action": v[j] for k, v in actions.items()}))
    return summary, detail


def score():
    import numpy as np

    meta = json.loads((DEST / "run.json").read_text())
    path = DEST / "predictions.csv"
    if meta["predictions_sha256"] != sha256(path.read_bytes()).hexdigest():
        raise ValueError("Prediction checksum mismatch")
    expected = [(name, seed) for name in ENDPOINTS for seed in SEEDS]
    if [(f["endpoint"], f["seed"]) for f in meta["fits"]] != expected:
        raise ValueError("Missing fit or inconsistent order")

    def key(row):
        return tuple(row[k] for k in ("endpoint", "parent", "child", "scaffold"))

    predictions = read(path)
    by_id = {key(r): r for r in predictions}
    panel = read(OUT / "calibrated_pairs" / "heldout.csv")
    if len(by_id) != len(predictions) or len(by_id) != len(panel) or set(by_id) != set(map(key, panel)):
        raise ValueError("Pair identity mismatch")
    references = read(OUT / "calibrated_pairs" / "risk.csv")
    summary, detail = [], []
    for name in ENDPOINTS:
        rows = [r for r in panel if r["endpoint"] == name]
        seeds = {f"seed_{s}": np.array([float(by_id[key(r)][f"seed_{s}"]) for r in rows]) for s in SEEDS}
        if not all(((0 <= values) & (values <= 1)).all() for values in seeds.values()):
            raise ValueError("Invalid classifier output")
        result, actions = evaluate(rows, seeds)
        ref, = [r for r in references if r["endpoint"] == name and r["method"] == "local"
                and r["shortlist"] == "60" and r["measure"] == "10"]
        for field in ("n", "copies", "errors", "auc"):
            np.testing.assert_allclose(result[0][field], float(ref[field]), atol=1e-12, rtol=0)
        summary.extend(result)
        detail.extend(actions)
        print(name, [(r["method"], round(r["auc"], 4), r["errors"]) for r in result], flush=True)
    write(DEST / "summary.csv", summary)
    write(DEST / "actions.csv", detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    for task in (prepare, train, score):
        actions.add_argument("--" + task.__name__, action="store_const", const=task, dest="task")
    parser.parse_args().task()
