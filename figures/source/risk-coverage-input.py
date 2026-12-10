"""Prepare the error rates and paired intervals for the five retention budgets."""
import csv
import math
import sys
from pathlib import Path

source = Path(sys.argv[1])
with source.open(newline="") as stream:
    rows = [r for r in csv.DictReader(stream) if r["panel"] == "Sanford-Burnham"]
with source.with_name("paired_differences.csv").open(newline="") as stream:
    paired = {
        int(r["target_percent"]): r for r in csv.DictReader(stream)
        if r["panel"] == "Sanford-Burnham" and r["reference"] == "similarity"
        and r["comparator"] == "transform_history"
    }

methods = ("similarity", "transform_history", "direct_pair")
destination = Path(__file__).with_name("sanford-risk-coverage.csv")
with destination.open("w", newline="") as stream:
    fields = ["retained_pct", "kept", *(m + "_errors" for m in methods),
              "difference_pp", "lower_pp", "upper_pp"]
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for coverage in (10, 25, 50, 75, 100):
        group = {r["method"]: r for r in rows if int(r["target_percent"]) == coverage}
        kept = int(paired[coverage]["kept"])
        assert set(group) == set(methods) and all(int(r["kept"]) == kept for r in group.values())
        difference = (int(group["transform_history"]["errors"]) - int(group["similarity"]["errors"])) / kept
        assert math.isclose(difference, float(paired[coverage]["risk_difference"]), abs_tol=1e-12)
        writer.writerow(dict(retained_pct=coverage, kept=kept,
                             **{m + "_errors": group[m]["errors"] for m in methods},
                             difference_pp=100*difference,
                             lower_pp=100*float(paired[coverage]["endpoint_component_025"]),
                             upper_pp=100*float(paired[coverage]["endpoint_component_975"])))
