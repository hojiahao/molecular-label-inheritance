"""Extract the three assay panels and their component-bootstrap intervals."""
import argparse
import csv
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("thresholds", type=Path, help="original outputs/thresholds.csv")
parser.add_argument(
    "extension", type=Path, nargs="?",
    help="Sanford–Burnham thresholds (default: source_extension/thresholds.csv beside the original)",
)
args = parser.parse_args()
here = Path(__file__).resolve().parent
extension = args.extension or args.thresholds.parent / "source_extension" / "thresholds.csv"
panels = (
    (args.thresholds, "group", ("AstraZeneca", "Biogen"), "bootstrap_025", "bootstrap_975"),
    (extension, "panel", ("Sanford-Burnham",), "component_lo", "component_hi"),
)
for path, name_key, assays, lower_key, upper_key in panels:
    with path.open(newline="") as stream:
        rows = {
            (row[name_key], float(row["cutoff"])): row
            for row in csv.DictReader(stream) if float(row["tolerance"]) == 1.0
        }
    for assay in assays:
        with (here / (assay + ".csv")).open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["cutoff", "error", "minus", "plus", "errors", "accepted"])
            for cutoff in (0.60, 0.70, 0.80):
                row = rows[assay, cutoff]
                error = 100 * int(row["errors"]) / int(row["accepted"])
                writer.writerow([
                    cutoff, error, error - 100 * float(row[lower_key]),
                    100 * float(row[upper_key]) - error, row["errors"], row["accepted"],
                ])
