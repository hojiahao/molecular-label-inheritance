"""Replay three-way label decisions on disjoint matched molecular pairs."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DEST = OUT / "assay_triage"


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (DEST / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(*parts):
    return sha256("|".join(parts).encode()).hexdigest()


@dataclass(frozen=True)
class Features:
    parent: str
    child: str
    scaffold: str
    similarity: float
    substitution: tuple


def features(row):
    identifiers = sorted((row["parent"], row["child"]))
    fragments = sorted((row["parent_fragment"], row["child_fragment"]))
    return Features(*identifiers, row["scaffold"], float(row["similarity"]), tuple(fragments))


def load_panels():
    development = []
    panels = defaultdict(dict)
    for row in read(OUT / "pairs.csv"):
        if row["split"] == "dev":
            development.append((features(row), int(row["error_gt_1"])))
        elif row["panel"] in {"AstraZeneca", "Biogen"} and row["accepted_070"] == "1":
            panels["solubility", row["panel"]][features(row)] = (
                "error" if row["error_gt_1"] == "1" else "within")
    for row in read(OUT / "logd/ranked_cases.csv"):
        if row["population"] == "fully_disjoint":
            panels["logD", "AstraZeneca"][features(row)] = (
                "error" if row["error_gt_1"] == "1" else "within")

    source = OUT / "source_extension"
    edits = {(r["parent"], r["child"]): r for r in read(source / "accepted_edits.csv")}
    for row in read(source / "interval_pairs.csv"):
        key = (row["parent"], row["child"])
        anchor = "parent" if key[0] < key[1] else "child"
        if key in edits and row[anchor + "_qualifier"] == "=":
            pair = features({**row, **edits[key]})
            panels["solubility", "Sanford-Burnham"][pair] = row["outcome_at_1"]
    return development, panels


def unique_pairs(pairs):
    kept, used = [], set()
    for p in sorted(pairs, key=lambda p: digest("matching-v1", p.parent, p.child)):
        if p.parent not in used and p.child not in used:
            kept.append(p)
            used.update((p.parent, p.child))
    return kept


class History:
    def __init__(self, labelled):
        self.edits = defaultdict(Counter)
        self.total = Counter()
        for pair, error in labelled:
            self.edits[pair.substitution][error] += 1
            self.total[error] += 1

    def risk(self, pair, prior):
        counts = self.edits.get(pair.substitution, {})
        return (counts.get(1, 0) + 5 * prior) / (sum(counts.values()) + 5)


def assign_actions(pairs, aq, local, method, percent):
    """Choose actions before receiving any candidate's assay outcome."""
    if not 0 <= percent <= 60:
        raise ValueError("Requested measurement fraction exceeds the shortlist budget.")
    if method not in {"similarity", "aq_history", "local_history", "shuffle"}:
        raise ValueError("Unknown measurement policy.")
    global_risk = aq.total[1] / sum(aq.total.values())
    scores = {}
    for pair in pairs:
        prior = aq.risk(pair, global_risk)
        scores[pair] = {"local_history": local.risk(pair, prior), "aq_history": prior,
                        "similarity": -pair.similarity,
                        "shuffle": digest("shuffle-v1", pair.parent, pair.child)}[method]
    shortlist = sorted(pairs, key=lambda p: (-p.similarity, p.parent, p.child))[:len(pairs)*6//10]
    order = sorted(shortlist, key=lambda p: (scores[p], p.parent, p.child), reverse=True)
    slots = len(pairs)*percent//100
    return {"retest": set(order[:slots]), "copy": set(order[slots:]),
            "reject": set(pairs) - set(shortlist)}, scores


def evaluate_panel(prop, assay, outcomes, development):
    partitions = {side: [] for side in ("calibrate", "test")}
    for p in outcomes:
        side = "calibrate" if int(digest("split-v1", p.scaffold), 16) % 10 < 4 else "test"
        partitions[side].append(p)
    calibration, testing = (unique_pairs(partitions[s]) for s in ("calibrate", "test"))
    assert {p.scaffold for p in calibration}.isdisjoint(p.scaffold for p in testing)
    labels = [(p, int(outcomes[p] == "error")) for p in calibration if outcomes[p] != "unresolved"]
    ids = {identifier for p in outcomes for identifier in (p.parent, p.child)}
    development_labels = [(p, e) for p, e in development if p.parent not in ids and p.child not in ids]
    aq = History(development_labels)
    local = History(labels)
    split_summary = dict(property=prop, source=assay, eligible=len(outcomes), aq_train=len(development_labels),
                         local_calibration=len(calibration), local_resolved=len(labels), test=len(testing),
                         test_scaffolds=len({p.scaffold for p in testing}))
    split_rows = [dict(property=prop, source=assay, partition=side, parent=p.parent, child=p.child,
                       scaffold=p.scaffold, outcome=outcomes[p])
                  for side, pairs in (("calibrate", calibration), ("test", testing)) for p in pairs]

    decisions, summaries = [], []
    for percent in (5, 10, 20):
        slots = len(testing)*percent//100
        copy_sets = {}
        for method in ("similarity", "aq_history", "local_history", "shuffle"):
            groups, priorities = assign_actions(testing, aq, local, method, percent)
            copies, queue, rejected = groups["copy"], groups["retest"], groups["reject"]
            copy_sets[method] = copies
            assert len(queue) == slots and len(copies) + slots + len(rejected) == len(testing)
            counted = {}
            for action, group in groups.items():
                counts = Counter(outcomes[p] for p in group)
                counted.update({action + "_" + s: counts[s] for s in ("within", "error", "unresolved")})
                for p in sorted(group, key=lambda p: (p.parent, p.child)):
                    decisions.append(dict(property=prop, source=assay, budget_pct=percent, policy=method,
                                          parent=p.parent, child=p.child, scaffold=p.scaffold, action=action,
                                          similarity=p.similarity, priority=priorities[p], outcome=outcomes[p]))
            ref = copy_sets["similarity"]
            extra = Counter(outcomes[p] for p in copies-ref)
            fewer = Counter(outcomes[p] for p in ref-copies)
            delta = extra["error"]-fewer["error"]
            summaries.append(dict(property=prop, source=assay, budget_pct=percent, policy=method,
                                  test=len(testing), copies=len(copies), retests=slots, rejected=len(rejected),
                                  **counted, diff_lower=delta-fewer["unresolved"],
                                  diff_upper=delta+extra["unresolved"]))
    return split_summary, split_rows, decisions, summaries


def main():
    development, panels = load_panels()
    DEST.mkdir(exist_ok=True)
    splits, assignment, decisions, results = [], [], [], []
    for (prop, assay), outcomes in sorted(panels.items()):
        info, pairs, rows, counts = evaluate_panel(prop, assay, outcomes, development)
        splits.append(info)
        assignment.extend(pairs)
        decisions.extend(rows)
        results.extend(counts)
    write("panels.csv", splits)
    write("split.csv", assignment)
    write("decisions.csv", decisions)
    write("summary.csv", results)


if __name__ == "__main__":
    main()
