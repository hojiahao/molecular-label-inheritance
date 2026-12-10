"""Write the supplement's blinded-decision replay table from the archived probabilities."""
import csv
from pathlib import Path
from sys import argv

source = Path(argv[1]) / "disagreement_decision_replay" / "decision_probabilities.csv"
with source.open(newline="") as stream:
    results = list(csv.DictReader(stream))
assert len(results) == 4
lines = []
for row in results:
    window = f"{row['lower_percentile']}--{row['upper_percentile']}"
    columns = [window, row["budget_per_arm"]]
    for field in ("p_point_sign_correct", "p_use_history", "p_retain_current_policy"):
        columns.append(f"{100 * float(row[field]):.2f}")
    lines.append(" & ".join(columns) + r" \\")
template = '\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nReporting window & Pairs per arm & Correct sign (\\%) & Select history (\\%) & Undecided (\\%) \\\\\n\\midrule\n\\input{tables/decision-replay}\n\\bottomrule\n\\end{tabular}'
Path(__file__).with_name("decision-replay.tex").write_text(template.replace(r"\input{tables/decision-replay}", "\n".join(lines)) + "\n")
