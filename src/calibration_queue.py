"""Choose an assay's measurement priority using only out-of-fold calibration data.

Compare how many errors each priority intercepts at the assay budget, instead
of choosing by AUC on the test panel. Tie order is fixed in CANDIDATES.
"""
import csv
import io
import argparse

from sklearn.model_selection import GroupKFold

from calibrated_pairs import DEST, ENDPOINTS, panel, rankers, read


CANDIDATES = ("similarity", "local", "phys_lr", "pair_lr", "fusion_lr", "pair_lgb")


def allocate(rows, risks):
    shortlist = sorted(range(len(rows)), key=lambda i: (
        -float(rows[i]["similarity"]), rows[i]["parent"], rows[i]["child"]))[:len(rows)*6//10]
    priority = sorted(shortlist, key=lambda i: (
        risks[i], rows[i]["parent"], rows[i]["child"]), reverse=True)
    requests = len(rows)//10
    return priority[:requests], priority[requests:]


def validation_predictions(calibration, smiles):
    groups = [row["scaffold"] for row in calibration]
    for fit, validate in GroupKFold(n_splits=5).split(calibration, groups=groups):
        train = [calibration[i] for i in fit]
        held = [calibration[i] for i in validate]
        if len(held) < 10:
            raise ValueError("At least ten pairs per validation fold are needed to spend one slot")
        assert set(r["scaffold"] for r in train).isdisjoint(r["scaffold"] for r in held)
        # Archived local scores were fitted on all calibration labels. Rebuild
        # them inside each split, including the history feature of the fusion.
        held = [{k: v for k, v in r.items() if k != "local_history"} for r in held]
        scores, _ = rankers(train, held, smiles)
        yield held, scores


def choose(calibration, smiles):
    catches = {name: [] for name in CANDIDATES}
    for held, scores in validation_predictions(calibration, smiles):
        for method in CANDIDATES:
            requests, _ = allocate(held, scores[method])
            catches[method].append(sum(int(held[j]["error"]) for j in requests))
    winner = max(CANDIDATES, key=lambda method: sum(catches[method]))
    return winner, catches


def evaluate(endpoint):
    calibration, test, smiles = panel(endpoint)
    method, counts = choose(calibration, smiles)
    scores, _ = rankers(calibration, test, smiles)
    requests, copies = allocate(test, scores[method])
    errors = sum(int(test[j]["error"]) for j in copies)
    reference, = [r for r in read(DEST / "risk.csv") if
                  (r["endpoint"], r["shortlist"], r["measure"], r["method"]) == (endpoint, "60", "10", method)]
    assert errors == int(reference["errors"]) and len(copies) == int(reference["copies"])
    return dict(endpoint=endpoint, calibration=len(calibration),
                **{name: sum(v) for name, v in counts.items()}, selected=method,
                requests=len(requests), copies=len(copies), errors=errors, auc=reference["auc"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = [evaluate(endpoint) for endpoint in ENDPOINTS]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = DEST / "calibration_queue.csv"
    if args.check:
        if path.read_text() != buf.getvalue():
            raise ValueError("Calibration replay differs from the archived choices")
    else:
        path.write_text(buf.getvalue())
    print(buf.getvalue())


if __name__ == "__main__":
    main()
