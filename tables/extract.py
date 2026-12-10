"""Write LaTeX table rows directly from the experiment's CSV results."""
import argparse
import csv
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("results", type=Path)
results = parser.parse_args().results
destination = Path(__file__).resolve().parent

def rows(filename):
    with (results / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))

tabs = [
    ("AstraZeneca", "AstraZeneca"),
    ("Biogen", "Biogen"),
    ("Sanford-Burnham", "Sanford--Burnham"),
    ("AqSolDB A-F", "AqSolDB A--F (dev.)"),
    ("AqSolDB G-I", "AqSolDB G--I"),
    ("BigSolDB exclusive", "BigSolDB"),
]
thresholds = {r["group"]: r for r in rows("thresholds.csv")
              if float(r["cutoff"]) == 0.70 and float(r["tolerance"]) == 1.0}
thresholds["Sanford-Burnham"] = next(r for r in rows("source_extension/thresholds.csv")
    if float(r["cutoff"]) == 0.70 and float(r["tolerance"]) == 1.0)
with (destination / "counts.tex").open("w") as output:
    print(r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}", r"\toprule", sep="\n", file=output)
    print(r"Source & Candidates & Accepted & Errors\\", r"\midrule", sep="\n", file=output)
    for key, label in tabs:
        if key == "AqSolDB A-F":
            print(r"\addlinespace[3pt]", file=output)
        r = thresholds[key]
        fields = [label] + [f"{int(r[f]):,}" for f in ("candidates", "accepted", "errors")]
        print(" & ".join(fields), r"\\", file=output)

    print(r"\bottomrule", r"\end{tabular*}", sep="\n", file=output)

def half_coverage(filename):
    return {(r["panel"], r["ranker"]): r for r in rows(filename)
            if float(r["target_coverage"]) == 0.5}

primary = half_coverage("ranking.csv")
sensitivity = half_coverage("kernel_sensitivity.csv")
rankers = [
    ("similarity", "Fingerprint similarity", primary),
    ("transform_history", "Substitution history", primary),
    ("predicted_delta", "Five-neighbor difference", primary),
    ("kernel_delta", "Kernel ridge difference", sensitivity),
    ("kernel_disagreement", "Kernel ridge disagreement", sensitivity),
]
external = {r["method"]: r for r in rows("source_ranking/ranking.csv")
            if r["panel"] == "Sanford-Burnham" and r["setting"] == "external"
            and float(r["coverage"]) == 0.5}
for key, _, data in rankers:
    data["Sanford-Burnham", key] = external[key if key == "similarity" else "aq_" + key]
assays = ("AstraZeneca", "Biogen", "Sanford-Burnham")
with (destination / "ranking.tex").open("w") as output:
    print(r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}", r"\toprule", sep="\n", file=output)
    print(r"Ranking rule & AZ & Biogen & SB\\", file=output)
    sizes = [primary[assay, "similarity"]["kept"] for assay in assays]
    print(" & ".join([""] + [f"({int(size):,})" for size in sizes]), r"\\", file=output)
    print(r"\midrule", file=output)
    for key, label, data in rankers:
        records = [data[assay, key] for assay in assays]
        if [r["kept"] for r in records] != sizes:
            raise ValueError(f"{key}: rankings retain different numbers of pairs")
        if key == "kernel_delta":
            print(r"\midrule", r"\multicolumn{4}{@{}l}{\emph{Kernel sensitivity checks}} \\", sep="\n", file=output)
        print(" & ".join([label] + [r["errors"] for r in records]), r"\\", file=output)
    direct = {r["panel"]: r for r in rows("source_ranking/direct_pair_half.csv")
              if r["method"] == "direct_pair"}
    assert all(int(direct[a]["kept"]) == int(n) for a, n in zip(assays, sizes))
    print(" & ".join(["Direct pair regression"] + [direct[a]["errors"] for a in assays]),
          r"\\", file=output)
    print(r"\bottomrule", r"\end{tabular*}", sep="\n", file=output)
