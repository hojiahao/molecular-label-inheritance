"""Evaluate frozen rankings and resample complete scaffolds with paired budgets."""
import numpy as np

from assay_triage import digest, read
from expansion_panel import DEST, PROPERTIES, write

DRAWS = 10_000
SEED = 20261216
METHODS = ("similarity", "aq_history", "local_history", "shuffle")


def test_rows(prop):
    return [r for r in read(DEST / "pairs.csv") if r["property"] == prop and r["partition"] == "test"]


def auc(scores, errors):
    _, group = np.unique(scores, return_inverse=True)
    counts = np.bincount(group)
    midranks = np.cumsum(counts) - (counts - 1) / 2
    positives = int(errors.sum())
    negatives = len(errors) - positives
    return (midranks[group] @ errors - positives * (positives + 1) / 2) / (positives * negatives)


def risk_table(panel, rows, errors):
    scores = {
        "external_mean": np.full(len(rows), float(panel["external_mean"])),
        "calibration_mean": np.full(len(rows), int(panel["cal_errors"]) / int(panel["calibration"])),
        "aq_history": np.array([float(r["aq_history"]) for r in rows]),
        "local_history": np.array([float(r["local_history"]) for r in rows]),
        "similarity": np.array([-float(r["similarity"]) for r in rows]),
    }
    risks = []
    for method, values in scores.items():
        row = dict(property=panel["property"], method=method, n=len(rows), errors=errors.sum(),
                   prevalence=errors.mean(), roc_auc=auc(values, errors), mean_risk="", brier="")
        if method != "similarity":
            row.update(mean_risk=values.mean(), brier=((errors - values) ** 2).mean())
        risks.append(row)
    return risks


def rank_orders(rows):
    # Descending IDs break score ties, ascending IDs break structural shortlist ties.
    shortlist = sorted(range(len(rows)), key=lambda i: (
        -float(rows[i]["similarity"]), rows[i]["parent"], rows[i]["child"]))
    priority = {}
    for method in METHODS:
        def rank(i):
            row = rows[i]
            if method == "similarity":
                score = -float(row["similarity"])
            elif method == "shuffle":
                score = digest("shuffle-v1", row["parent"], row["child"])
            else:
                score = float(row[method])
            return score, row["parent"], row["child"]
        priority[method] = np.array(sorted(range(len(rows)), key=rank, reverse=True))
    return np.array(shortlist), priority


def take_prefix(weights, order, budget):
    # A scaffold drawn twice contributes two copies of each pair in that replicate.
    ordered = weights[order]
    selected = np.zeros_like(weights)
    before = np.cumsum(ordered) - ordered
    selected[order] = np.minimum(ordered, np.maximum(budget - before, 0))
    return selected


def route(weights, orders, percent):
    shortlist, priority = orders
    total = int(weights.sum())
    kept = take_prefix(weights, shortlist, total * 6 // 10)
    n = total * percent // 100
    for method, order in priority.items():
        measured = take_prefix(kept, order, n)
        yield method, kept - measured, measured


def paired_bootstrap(rows, errors, orders):
    groups, index = np.unique([r["scaffold"] for r in rows], return_inverse=True)
    rng = np.random.default_rng(SEED)
    differences = np.empty((DRAWS, 2))
    shortlist, priority = orders
    for step in range(DRAWS):
        ids = rng.integers(len(groups), size=len(groups))
        weight = np.bincount(ids, minlength=len(groups))[index]
        n = int(weight.sum())
        kept = take_prefix(weight, shortlist, n * 6 // 10)
        slots = n // 10
        copies = n * 6 // 10 - slots
        saved = [take_prefix(kept, priority[m], slots) @ errors for m in METHODS[:3]]
        differences[step] = (saved[0] - np.asarray(saved[1:])) / copies
    return differences


def compare(prop, rows, errors):
    orders = rank_orders(rows)
    results, decisions = [], []
    draws = paired_bootstrap(rows, errors, orders)
    for percent in (5, 10, 20):
        policies = list(route(np.ones(len(rows), dtype=int), orders, percent))
        _, ref_copy, ref_measure = policies[0]
        for method, copies, measured in policies:
            assert measured.sum() == len(rows) * percent // 100
            assert np.array_equal(copies + measured, ref_copy + ref_measure)
            for r, copy, request in zip(rows, copies, measured):
                action = "copy" if copy else "measure" if request else "withhold"
                decisions.append(dict(property=prop, budget=percent, method=method, parent=r["parent"],
                                      child=r["child"], action=action, error=r["error"]))
            delta = ((copies - ref_copy) @ errors) / copies.sum()
            result = dict(property=prop, budget=percent, method=method, n=len(rows),
                          copies=copies.sum(), measured=measured.sum(), copy_errors=copies @ errors,
                          queue_errors=measured @ errors, error_rate=(copies @ errors) / copies.sum(),
                          delta=delta, low="", high="", p="", holm_p="")
            if percent == 10 and method in METHODS[1:3]:
                simulated = draws[:, METHODS.index(method) - 1]
                low, high = np.quantile(simulated, [.025, .975])
                count = np.count_nonzero(np.abs(simulated - delta) >= abs(delta))
                result.update(low=low, high=high, p=(1 + count) / (1 + DRAWS))
            results.append(result)
    return results, decisions


def main():
    risk, summary, assignments = [], [], []
    for panel in read(DEST / "panels.csv"):
        prop = panel["property"]
        rows = test_rows(prop)
        errors = np.array([int(r["error"]) for r in rows])
        risk.extend(risk_table(panel, rows, errors))
        results, decisions = compare(prop, rows, errors)
        summary.extend(results)
        assignments.extend(decisions)
    tests = sorted((r for r in summary if r["p"] != ""), key=lambda r: r["p"])
    assert len(tests) == 2 * len(PROPERTIES)
    adjusted = 0
    for i, row in enumerate(tests):
        adjusted = max(adjusted, min(1, (len(tests) - i) * row["p"]))
        row["holm_p"] = adjusted
    write("risk.csv", risk)
    write("budget.csv", summary)
    write("decisions.csv", assignments)
    for row in summary:
        if row["budget"] == 10:
            print(row, flush=True)


if __name__ == "__main__":
    main()
