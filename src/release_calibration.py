"""Retrospective stress test of the unchanged allocator on earlier panels."""
import argparse
from collections import defaultdict

from adaptive_audit import candidate_designs
from assay_triage import OUT, read
from release_transfer import save, shortlist


def historical_scores(queues):
    from calibration_queue import panel, validation_predictions

    for endpoint, queue in queues.items():
        train, _, smiles = panel(endpoint)
        for fold, (held, scores) in enumerate(validation_predictions(train, smiles)):
            for row, score in zip(held, scores[queue["selected"]], strict=True):
                yield dict(endpoint=endpoint, fold=fold, parent=row["parent"], child=row["child"],
                           scaffold=row["scaffold"], similarity=row["similarity"],
                           error=row["error"], risk=f"{score:.12g}")


def replay(queues, scores):
    archived = {(r["endpoint"], int(r["ceiling_pct"]), int(r["core_pct"]), int(r["audit_pct"])): r
                for r in read(OUT / "finite_batch_audit/partial_release.csv")
                if r["arm"] == "calibration_choice"}
    folds = defaultdict(list)
    for r in scores:
        folds[r["endpoint"], int(r["fold"])].append(r)
    for endpoint, queue in queues.items():
        history = []
        caught = 0
        for f in range(5):
            group = folds[endpoint, f]
            ordered = [(r["scaffold"], int(r["error"])) for r in shortlist(group)]
            caught += sum(err for _, err in ordered[-(len(group)//10):])
            history.append(ordered)
        if caught != int(queue[queue["selected"]]):
            raise ValueError("Calibration ranking differs from original queue")
        for q in (10, 20, 30):
            options = candidate_designs(history, int(queue["copies"]), int(queue["requests"]), q)
            winner = max(options, key=lambda row: row["predicted_copies"])
            for opt in options:
                actual = archived[endpoint, q, opt["core_pct"], opt["audit_pct"]]
                if (actual["method"] != queue["selected"] or int(actual["core"]) != opt["core"]
                        or int(actual["audits"]) != opt["audits"]):
                    raise ValueError("Release arm mismatch")
                yield dict(endpoint=endpoint, method=actual["method"], selected=int(opt is winner),
                           **opt, expected_copies=actual["expected_copies"],
                           expected_correct_copies=actual["expected_correct_copies"],
                           unsafe_release_probability=actual["unsafe_release_probability"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = OUT / "calibrated_pairs/calibration_queue.csv"
    queues = {r["endpoint"]: r for r in read(source)}
    if not args.check:
        save("development_ranks.csv", list(historical_scores(queues)), False)
    scores = read(OUT / "independent_release/development_ranks.csv")
    results = list(replay(queues, scores))
    save("development.csv", results, args.check)
    for r in results:
        if r["selected"] and r["ceiling_pct"] == 20:
            print(r["endpoint"], r["core_pct"], r["audit_pct"], r["expected_copies"])
