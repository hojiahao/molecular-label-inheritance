"""Extract the censored-comparison bounds and feasible assignments for the table."""
import csv
import sys
from pathlib import Path

source = Path(sys.argv[1]) / "disagreement_cap/sensitivity.csv"
with source.open(newline="") as stream:
    records = list(csv.DictReader(stream))

def signed(value):
    number = int(value)
    # Protect thousands separators from TeX's mathematical punctuation spacing.
    value = f"{abs(number):,}".replace(",", "{,}")
    return ("$-" if number < 0 else "$+") + value + "$"

table = [
    r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
    r"& \multicolumn{2}{c}{Outer bounds} & \multicolumn{2}{c}{Feasible assignments} \\",
    r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
    r"Cap $f$ & Lower & Upper & Lower example & Upper example \\", r"\midrule",
]
table.append(r"\multicolumn{5}{@{}l}{\emph{Reported limits and factor cap}} \\")
for row in records:
    label = row["cap"]
    if label in {"3", "5"}:
        label = r"\textbf{" + label + "}"
    columns = ["outer_lower", "outer_upper", "feasible_low", "feasible_high"]
    table.append(" & ".join([label] + [signed(row[k]) for k in columns]) + r" \\")
table.extend([r"\midrule",r"\multicolumn{5}{@{}l}{\emph{Additional nominal filtrate ceiling of 200 $\mu$M}} \\"])
with (source.parent / "filtrate_sensitivity.csv").open(newline="") as stream:
    for row in csv.DictReader(stream):
        if row["factor"] in {"3","5","10"}:
            columns = ["outer_lower","outer_upper","feasible_lower","feasible_upper"]
            table.append(" & ".join([row["factor"]] + [signed(row[k]) for k in columns]) + r" \\")
table.extend([r"\bottomrule", r"\end{tabular}"])
Path(__file__).with_name("disagreement-caps.tex").write_text("\n".join(table) + "\n")
