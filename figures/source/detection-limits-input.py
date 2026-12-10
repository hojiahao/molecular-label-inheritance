"""Write the two feasible, shared-molecule completions used in the figure."""
import csv
import sys
from pathlib import Path

input_path = Path(sys.argv[1]) / "source_ranking" / "censored_witnesses.csv"
with input_path.open() as stream:
    rows = {r["completion"]: r for r in csv.DictReader(stream)}
with Path(__file__).with_name("detection-limits-data.tex").open("w") as out:
    for name, case in (("First", "history_lower"), ("Second", "history_higher")):
        row = rows[case]
        for key, col in (("History", "history_errors"), ("Similarity", "similarity_errors")):
            out.write(r"\def\%s%s{%d}" % (name, key, int(row[col])) + "\n")
        out.write(r"\def\%sRate{%.2f}" % (name, 100*float(row["risk_difference"])) + "\n")
