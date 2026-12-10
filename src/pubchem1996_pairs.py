"""Replay the frozen matched-pair verifier for exact and one-sided solubility records."""
import csv
import math
from collections import defaultdict
from contextlib import ExitStack

from chemistry import cuts, fingerprint, matched_pairs
from pubchem1996_records import DEST

PAIR_FIELDS = ["panel", "split", "source", "temperature_K", "method", "nominal_pH", "parent", "child",
               "parent_raw_ids", "child_raw_ids", "parent_smiles", "child_smiles", "scaffold", "core",
               "parent_fragment", "child_fragment", "similarity", "accepted_070", "parent_logs", "child_logs",
               "abs_delta", "error_gt_1", "edge_of_assay"]
BOUND_FIELDS = ["parent", "child", "parent_sid", "child_sid", "scaffold", "similarity", "parent_qualifier",
                "child_qualifier", "parent_log_bound", "child_log_bound", "min_abs_delta", "max_abs_delta",
                "outcome_at_1", "seen_dev_edit", "seen_dev_scaffold"]
EDIT_FIELDS = ["parent", "child", "parent_fragment", "child_fragment"]
PANEL = "Sanford-Burnham"
METHOD = "PBS, 2% DMSO, 18-24 h, 200 uM, chemiluminescent nitrogen detection"


def bounds(value, qualifier):
    lo = -math.inf if qualifier == "<" else value
    hi = math.inf if qualifier == ">" else value
    return lo, hi


def pair_bounds(a, b):
    left, right = bounds(float(a["log_bound"]), a["qualifier"]), bounds(
        float(b["log_bound"]), b["qualifier"])
    minimum = max(0, left[0]-right[1], right[0]-left[1])
    maximum = max(left[1]-right[0], right[1]-left[0])
    # With one-sided bounds each difference has a defined value in the extended reals.
    return minimum, maximum


def main():
    with (DEST / "endpoints.csv").open() as file:
        groups = defaultdict(dict)
        for r in csv.DictReader(file):
            groups[r["scaffold"]][r["identity"]] = r
    with (DEST.parent / "pairs.csv").open() as file:
        dev = [r for r in csv.DictReader(file) if r["split"] == "dev"]
    edits = {tuple(sorted((r["parent_fragment"], r["child_fragment"]))) for r in dev}
    scaffolds = {r["scaffold"] for r in dev}
    dev_ids = {r[k] for r in dev for k in ["parent", "child"]}
    paths = [DEST / "pairs.csv", DEST / "interval_pairs.csv", DEST / "accepted_edits.csv"]
    total = exact = 0
    with ExitStack() as stack:
        writers = []
        for path, fields in zip(paths, [PAIR_FIELDS, BOUND_FIELDS, EDIT_FIELDS]):
            file = stack.enter_context(path.with_suffix(".partial").open("w", newline=""))
            w = csv.DictWriter(file, fields, lineterminator="\n")
            w.writeheader()
            writers.append(w)
        point_writer, interval_writer, edit_writer = writers
        for scaffold, endpoints in sorted(groups.items()):
            assert dev_ids.isdisjoint(endpoints)
            molecules = {key: (r["smiles"], scaffold) for key, r in endpoints.items()}
            for pid, cid, sim, scaf, core, left, right in matched_pairs(molecules):
                a, b = endpoints[pid], endpoints[cid]
                minimum, maximum = pair_bounds(a, b)
                assert not math.isnan(maximum) and 0 <= minimum <= maximum
                outcome = "error" if minimum > 1 else ("within" if maximum <= 1 else "unresolved")
                interval_writer.writerow(dict(zip(BOUND_FIELDS, [pid, cid, a["sid"], b["sid"], scaf, sim,
                                                                 a["qualifier"], b["qualifier"], a["log_bound"], b["log_bound"], minimum, maximum, outcome,
                                                                 int(tuple(sorted((left, right))) in edits), int(scaf in scaffolds)])))
                if sim >= 0.7:
                    edit_writer.writerow(dict(zip(EDIT_FIELDS, [pid, cid, left, right])))
                total += 1
                if a["qualifier"] == b["qualifier"] == "=":
                    assert minimum == maximum
                    point_writer.writerow(dict(zip(PAIR_FIELDS, [PANEL, "external", "PubChem AID 1996", "", METHOD,
                                                                 7.4, pid, cid, a["sid"], b["sid"], a["smiles"], b["smiles"], scaf, core, left, right, sim,
                                                                 int(sim >= .7), a["log_bound"], b["log_bound"], maximum, int(maximum > 1), 0])))
                    exact += 1
            cuts.cache_clear()
            fingerprint.cache_clear()
    for path in paths:
        path.with_suffix(".partial").replace(path)
    print(f"{total} structural candidate pairs; {exact} with two point observations", flush=True)


if __name__ == "__main__":
    main()
