"""Route one batch of structurally eligible molecular edits without recipient measurements."""
import argparse
import csv
import json
import math
from pathlib import Path

from assay_triage import Features, History, assign_actions

INPUT_COLUMNS = ("parent", "child", "parent_value", "parent_fragment", "child_fragment",
                 "scaffold", "similarity")
ACTION = {"copy": "COPY", "retest": "MEASURE", "reject": "WITHHOLD"}


def history_from_counts(records):
    history = History([])
    for left, right, within, errors in records:
        if not all(isinstance(v, int) and v >= 0 for v in (within, errors)):
            raise ValueError("Calibration counts must be nonnegative integers.")
        key = tuple(sorted((left, right)))
        if key in history.edits:
            raise ValueError("Duplicate fragment pair in the calibration model.")
        history.edits[key].update({0: within, 1: errors})
        history.total.update({0: within, 1: errors})
    return history


def read_candidates(path):
    values, observed = {}, set()
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or sorted(reader.fieldnames) != sorted(INPUT_COLUMNS):
            raise ValueError("Use the seven documented input fields. Recipient readings must be withheld.")
        for n, row in enumerate(reader, 2):
            if any(key is None or not val or not val.strip() for key, val in row.items()):
                raise ValueError(f"Missing or extra field at row {n}.")
            parent, child = row['parent'], row['child']
            if parent == child or parent in observed or child in observed:
                raise ValueError(f"Each molecule can occur only once per batch (row {n}).")
            observed.update((parent, child))
            value = float(row["parent_value"])
            similarity = float(row["similarity"])
            if not math.isfinite(value) or not 0.70 <= similarity <= 1.0:
                raise ValueError(f"Expected a finite parent value and eligible similarity at row {n}.")
            edit = tuple(sorted((row["parent_fragment"], row["child_fragment"])))
            pair = Features(parent, child, row["scaffold"], similarity, edit)
            values[pair] = value
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path, help="JSON substitution counts from earlier measurements")
    parser.add_argument("candidates", type=Path, help="CSV with known parent values and structural features")
    parser.add_argument("--property", required=True, help="Property identifier in the calibration model")
    parser.add_argument("--source", required=True, help="Measurement source in the calibration model")
    parser.add_argument("--budget-pct", type=int, default=10, choices=range(61), metavar="0..60")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {args.calibration.resolve(), args.candidates.resolve()}:
        parser.error("Write decisions to a separate output file.")
    with args.calibration.open() as f:
        model = json.load(f)
    if (model["property"], model["source"]) != (args.property, args.source):
        parser.error("The calibration file must correspond to the selected property and measurement source.")
    if model.get("tolerance_log10") != 1:
        parser.error("This policy was evaluated for a one-log-unit copy tolerance.")
    aq = history_from_counts(model['external'])
    local = history_from_counts(model['local'])
    if not sum(aq.total.values()):
        parser.error("The external calibration must include at least one resolved pair.")
    values = read_candidates(args.candidates)
    groups, priorities = assign_actions(values, aq, local, 'local_history', args.budget_pct)
    actions = {p: ACTION[group] for group, pairs in groups.items() for p in pairs}
    with args.output.open('w', newline='') as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(['property', 'source', 'parent', 'child', 'action', 'copied_label',
                         'similarity', 'historical_error_score'])
        for p in sorted(values, key=lambda p: (p.parent, p.child)):
            action = actions[p]
            writer.writerow([args.property, args.source, p.parent, p.child, action,
                             values[p] if action == 'COPY' else '', p.similarity, priorities[p]])


if __name__ == '__main__':
    main()
