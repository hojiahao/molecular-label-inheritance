"""Measure what the local assay contributes beyond the external substitution prior."""
import csv
from collections import Counter, defaultdict

from assay_triage import DEST


def compare(rows):
    panels = defaultdict(lambda: {"local_history": {}, "aq_history": {}})
    for row in rows:
        policy = row["policy"]
        if policy in {"local_history", "aq_history"}:
            key = row["property"], row["source"], int(row["budget_pct"])
            pair = row["parent"], row["child"]
            decisions = panels[key][policy]
            if pair in decisions:
                raise ValueError("Duplicated molecular pair within a policy and budget.")
            decisions[pair] = row["action"], row["outcome"]

    for (prop, source, budget), decisions in sorted(panels.items()):
        local, external = decisions["local_history"], decisions["aq_history"]
        if local.keys() != external.keys():
            raise ValueError("Policies were scored on different populations.")
        moved_to_request, moved_to_copy = Counter(), Counter()
        copies = requests = rejected = 0
        for pair, (action, outcome) in local.items():
            prior_action, prior_outcome = external[pair]
            if outcome != prior_outcome or (action == "reject") != (prior_action == "reject"):
                raise ValueError("A measured outcome or shortlist differs across policies.")
            copies += action == "copy"
            requests += action == "retest"
            rejected += action == "reject"
            if action != prior_action:
                (moved_to_request if action == "retest" else moved_to_copy)[outcome] += 1
        exchanged = sum(moved_to_request.values())
        if exchanged != sum(moved_to_copy.values()):
            raise ValueError("Unequal measurement budgets for the paired comparison.")
        difference = moved_to_copy["error"] - moved_to_request["error"]
        yield dict(property=prop, source=source, budget=budget, n=len(local),
                   copies=copies, requests=requests, rejected=rejected, exchanged_slots=exchanged,
                   promoted_definite_errors=moved_to_request["error"],
                   promoted_unresolved=moved_to_request["unresolved"],
                   demoted_definite_errors=moved_to_copy["error"],
                   demoted_unresolved=moved_to_copy["unresolved"],
                   lower=difference - moved_to_request["unresolved"],
                   upper=difference + moved_to_copy["unresolved"])


if __name__ == "__main__":
    with (DEST / "decisions.csv").open(newline="") as stream:
        rows = list(compare(csv.DictReader(stream)))
    with (DEST / "local_vs_external.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
