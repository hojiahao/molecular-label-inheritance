"""Run a descriptive 3 x 3 smoothing audit on the frozen 10% assay queues.

From the repository root: python3 -B src/smoothing_sensitivity.py
No fitting, model selection, or re-partitioning uses the test observations.
"""

import csv
from itertools import product

from assay_triage import Features, History, OUT, assign_actions, features, read

ARCHIVE = OUT / "expansion_transfer"
WEIGHTS = (1, 5, 20)


class SmoothedHistory(History):
    def __init__(self, labels, weight):
        super().__init__(labels)
        self.weight = weight

    def risk(self, pair, prior):
        counts = self.edits.get(pair.substitution, {})
        return (counts.get(1, 0) + self.weight * prior) / (sum(counts.values()) + self.weight)


def expansion_panels(development):
    endpoints = read(ARCHIVE / "endpoints.csv")
    ids = {r["identity"] for r in endpoints}
    cores = {r["scaffold"] for r in endpoints}
    external = [(p, y) for p, y in development if p.parent not in ids and p.child not in ids
                and p.scaffold not in cores]
    pairs = read(ARCHIVE / "pairs.csv")
    actions = read(ARCHIVE / "decisions.csv")
    for prop in ("KSOL", "LogD"):
        calibration, test = {}, {}
        for row in pairs:
            if row["property"] != prop:
                continue
            pair = Features(row["parent"], row["child"], row["scaffold"], float(row["similarity"]),
                            (row["fragment1"], row["fragment2"]))
            subset = calibration if row["partition"] == "calibration" else test
            subset[pair] = int(row["error"])
        expected = {(r["parent"], r["child"]) for r in actions
                    if r["property"] == prop and r["method"] == "local_history"
                    and r["budget"] == "10" and r["action"] == "copy"}
        yield prop, external, calibration, test, expected


def astrazeneca_panels(development, all_pairs):
    assay = OUT / "assay_triage"
    split = read(assay / "split.csv")
    actions = read(assay / "decisions.csv")
    solubility = [features(r) for r in all_pairs if r["panel"] == "AstraZeneca"
                  and r["accepted_070"] == "1"]
    logd = [features(r) for r in read(OUT / "logd/ranked_cases.csv") if r["population"] == "fully_disjoint"]
    for prop, panel in (("solubility", solubility), ("logD", logd)):
        pairs = {(p.parent, p.child): p for p in panel}
        ids = {key for pair in pairs for key in pair}
        external = [(p, y) for p, y in development if p.parent not in ids and p.child not in ids]
        calibration, test = {}, {}
        for row in split:
            if row["source"] != "AstraZeneca" or row["property"] != prop:
                continue
            pair = pairs[row["parent"], row["child"]]
            subset = calibration if row["partition"] == "calibrate" else test
            subset[pair] = {"error": 1, "within": 0}[row["outcome"]]
        expected = {(r["parent"], r["child"]) for r in actions
                    if r["source"] == "AstraZeneca" and r["property"] == prop
                    and r["policy"] == "local_history" and r["budget_pct"] == "10"
                    and r["action"] == "copy"}
        yield "AZ-" + prop, external, calibration, test, expected


def sweep(name, external, calibration, test, expected):
    if {p.scaffold for p in calibration}.intersection(p.scaffold for p in test):
        raise ValueError(f"Calibration/test scaffold overlap: {name}")
    for ext, loc in product(WEIGHTS, repeat=2):
        prior = SmoothedHistory(external, ext)
        local = SmoothedHistory(calibration.items(), loc)
        actions, _ = assign_actions(list(test), prior, local, "local_history", 10)
        copies = actions["copy"]
        recipients = {(p.parent, p.child) for p in copies}
        if (ext, loc) == (5, 5) and recipients != expected:
            raise ValueError(f"Primary requests differ from the archive: {name}")
        yield dict(endpoint=name, external_weight=ext, local_weight=loc,
                   external_pairs=len(external), calibration=len(calibration), n=len(test),
                   requests=len(actions["retest"]), copies=len(copies),
                   errors=sum(test[p] for p in copies), replaced=len(expected - recipients))


def main():
    all_pairs = read(OUT / "pairs.csv")
    development = [(features(r), int(r["error_gt_1"])) for r in all_pairs if r["split"] == "dev"]
    panels = [*expansion_panels(development), *astrazeneca_panels(development, all_pairs)]
    rows = [row for panel in panels for row in sweep(*panel)]
    path = OUT / "calibrated_pairs" / "smoothing.csv"
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


if __name__ == "__main__":
    main()
