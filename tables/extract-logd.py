"""Extract equal-retention comparisons for the paper."""
import csv
import sys
from pathlib import Path

outputs = Path(sys.argv[1]) / "logd"
with (outputs / "risk.csv").open() as stream:
    counts = {
        (row["population"], row["method"]): row for row in csv.DictReader(stream)
        if int(row["target_percent"]) == 50 and float(row["tolerance"]) == 1.0
    }
with (outputs / "paired_differences.csv").open() as stream:
    contrasts = {
        row["population"]: row for row in csv.DictReader(stream)
        if int(row["target_percent"]) == 50
        and row["reference"] == "similarity" and row["comparator"] == "solubility_history"
    }
rows = []
for population, label in (
    ("primary", "Development-disjoint"),
    ("fully_disjoint", "All panels disjoint"),
    ("logd_scaffold_holdout", "Held-out scaffolds"),
):
    sim = counts[population, "similarity"]
    hist = counts[population, "solubility_history"]
    delta = 100 * float(contrasts[population]["difference"])
    cells = (label, sim["kept"], sim["errors"], hist["errors"], "$" + f"{delta:+.2f}" + "$")
    rows.append(" & ".join(cells) + r" \\")
Path(__file__).with_name("logd-rows.tex").write_text('\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lrrrr@{}}\n\\toprule\nTest pairs & Kept & Sim. & Hist. & $\\Delta$\\\\\n\\midrule\n' + "\n".join(rows) + '\n\\bottomrule\n\\end{tabular*}\n')
