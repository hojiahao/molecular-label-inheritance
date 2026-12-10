"""Select a label-copy policy for the fixed AID 1996 panel after blinded adjudication."""
import argparse
import csv
import io
import json
import sys
from collections import Counter
from pathlib import Path

from remeasure_design import ARMS, DENOM, DEST, LOCKS, OUT, analyze_sample, code, count_interval, digest, read, store_new

# The agreed populations and their exact, versioned random sample are part of the estimand.
FROZEN = {
    "counts.csv": "9f658afed9b0338c375467cc5417cf27f639534d27106ce7f0112d3236b63bd6",
    "sample.csv": "203759217b53d81c0e03fe9e7946418bf304fee9a8e26bc7217791728b965eba",
}


def frozen_inputs():
    for name, checksum in FROZEN.items():
        if digest(DEST / name) != checksum:
            raise ValueError(f"Frozen sampling design differs at {name}")
    counts = {
        row["arm"]: {field: int(row[field]) for field in ("error", "within", "unresolved")}
        for row in read(DEST / "counts.csv")
    }
    return counts, read(DEST / "sample.csv")


def decision(lower_count, upper_count):
    """Negative differences favor history. Touching zero leaves both policies admissible."""
    if lower_count > upper_count:
        raise ValueError("Inverted interval")
    if upper_count < 0:
        return "use_history"
    if lower_count > 0:
        return "use_similarity"
    return "retain_current_policy"


def analyze(counts, sample, adjudications, closed):
    arms, stats = analyze_sample(counts, sample, adjudications)
    if closed:
        if adjudications is None:
            raise ValueError("The final return must account for the entire frozen draw")
        with adjudications.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        # analyze_sample validated identifiers, uniqueness, labels and evidence for definite calls.
        if len(rows) != len(sample) or any(not r["outcome"].strip() or not r["evidence"].strip() for r in rows):
            raise ValueError("At closure every sampled pair needs a disposition and an evidence or missingness record")
    history, similarity = arms
    known_difference = stats["known_error_count_difference"]
    lower = known_difference + history["lower_errors"] - similarity["upper_errors"]
    upper = known_difference + history["upper_errors"] - similarity["lower_errors"]
    n_observed = sum(row["sampled"] - row["missing"] for row in arms)
    status = "closed" if closed else "open"
    return dict(
        estimand="error rate of history minus error rate of similarity on the frozen panel",
        analysis_status=status,
        definite_pair_outcomes=n_observed,
        sampled_pairs=len(sample),
        selected_pairs_per_policy=DENOM,
        decision=decision(lower, upper) if closed else "await_final_readout",
        interval_95_count=[lower, upper],
        interval_95_percentage_points=[100 * lower / DENOM, 100 * upper / DENOM],
        estimated_difference_percentage_points=(
            None if stats["ht_difference"] is None else 100 * stats["ht_difference"]
        ),
        deterministic_outer_percentage_points=[
            100 * stats["deterministic_outer_lower"], 100 * stats["deterministic_outer_upper"]
        ],
        assumptions="fixed stratum outcomes, comparable independent readout, original definite outcomes maintained",
        adjudications_sha256=digest(adjudications) if adjudications else None,
        frozen_inputs_sha256=FROZEN,
        strata=arms,
    )


def complete_readout_frontier(counts, sample):
    """For each history error count, find which similarity counts allow a directional choice."""
    h_arm, s_arm = ARMS
    n = Counter(row["arm"] for row in sample)
    fixed = counts[h_arm]["error"] - counts[s_arm]["error"]
    ranges = {
        arm: [count_interval(counts[arm]["unresolved"], n[arm], e, 0) for e in range(n[arm] + 1)]
        for arm in ARMS
    }
    for e_history, (h_low, h_high) in enumerate(ranges[h_arm]):
        choices = [
            decision(fixed + h_low - s_high, fixed + h_high - s_low)
            for s_low, s_high in ranges[s_arm]
        ]
        yield dict(
            hypothetical_history_errors=e_history,
            max_similarity_errors_favoring_similarity=max(
                (i for i, action in enumerate(choices) if action == "use_similarity"), default=""
            ),
            min_similarity_errors_favoring_history=min(
                (i for i, action in enumerate(choices) if action == "use_history"), default=""
            ),
        )


def export_selected_pairs(result, incumbent, path):
    """Emit a selection manifest, without imputing any censored parent measurement."""
    if result["analysis_status"] != "closed" or incumbent not in ("similarity", "transform_history"):
        raise ValueError("Export requires a closed return and a prespecified current policy")
    selected = {
        "use_history": "transform_history",
        "use_similarity": "similarity",
        "retain_current_policy": incumbent,
    }[result["decision"]]
    masks = OUT / "source_ranking/censored_selection.csv"
    if digest(masks) != LOCKS[masks]:
        raise ValueError("Policy masks differ from the fixed selections")
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("pair_id", "parent", "child"))
    retained = additions = 0
    for row in read(masks):
        if row[selected] == "1":
            parent, child = row["parent"], row["child"]
            writer.writerow((code("P", parent + "|" + child), parent, child))
            retained += 1
            additions += int(row[incumbent] == "0")
    if retained != DENOM:
        raise ValueError("Unexpected final selection size")
    store_new(path.parent, path.name, output.getvalue())
    return dict(policy=selected, incumbent=incumbent, total=retained,
                added_vs_incumbent=additions, removed_vs_incumbent=additions,
                sha256=digest(path), frozen_masks_sha256=LOCKS[masks])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--adjudications", type=Path, help="pair_id,outcome,evidence return from the frozen draw")
    cli.add_argument("--closed", action="store_true", help="single final readout after the sample has been closed")
    cli.add_argument("--frontier", action="store_true", help="emit hypothetical complete-readout threshold table")
    cli.add_argument("--selection-manifest", type=Path, help="write pair IDs selected after closure")
    cli.add_argument("--current-policy", choices=["similarity", "transform_history"],
                     help="policy registered by the receiving pipeline before the readout")
    args = cli.parse_args()
    if args.closed and args.adjudications is None:
        cli.error("--closed requires the final adjudication return")
    if args.frontier and (args.adjudications is not None or args.closed):
        cli.error("--frontier is a design calculation without outcomes")
    if bool(args.current_policy) != bool(args.selection_manifest) or (args.selection_manifest and not args.closed):
        cli.error("Export requires --selection-manifest, --current-policy and --closed together")
    counts, sample = frozen_inputs()
    if args.frontier:
        rows = list(complete_readout_frontier(counts, sample))
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    else:
        result = analyze(counts, sample, args.adjudications, args.closed)
        if args.selection_manifest:
            result["selection_manifest"] = export_selected_pairs(result, args.current_policy, args.selection_manifest)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
