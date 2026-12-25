"""Build the ExpansionRx tables and paired-contrast plot from audited CSV files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("results", type=Path, help="The expansion_transfer output directory")
source = parser.parse_args().results
dest = Path(__file__).resolve().parent
checksums = json.loads((source / "audit.json").read_text())["outputs"]


def load(name, *keys):
    path = source / (name + ".csv")
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksums[path.name]:
        raise ValueError(f"{path} changed after the decision audit")
    with path.open(newline="") as stream:
        return {tuple(r[k] for k in keys): r for r in csv.DictReader(stream)}


def row(stream, *cells):
    print(" & ".join(map(str, cells)), r"\\", file=stream)


def bold(value):
    return r"\textbf{" + str(value) + "}"


def interval(data, fields, scale=1):
    return "".join("{%.7f}" % (scale * float(data[f])) for f in fields)


risk = load("risk", "property", "method")
decision = load("budget", "property", "budget", "method")
downstream = load("downstream", "property", "model", "strategy")
properties = [("KSOL", "Solubility"), ("LogD", r"$\log D$")]
models = [("5nn", "5-NN"), ("ridge", "Ridge")]
methods = ["similarity", "aq_history", "local_history", "shuffle"]

with (dest / "expansion-actions.tex").open("w") as out:
    for prop, label in properties:
        policies = [decision[prop, "10", name] for name in methods]
        n, copied, slots = (int(policies[0][key]) for key in ("n", "copies", "measured"))
        for policy in policies:
            if int(policy["copies"]) != copied or int(policy["measured"]) != slots:
                raise ValueError("Unmatched action counts")
        errors = [int(policy["copy_errors"]) for policy in policies]
        endpoint = "solubility" if prop == "KSOL" else label
        cells = [bold(e) if e == min(errors) else str(e) for e in errors]
        for i in range(1, len(errors)):
            cells[i] += rf"\errordelta{{{errors[i]}}}{{{errors[0]}}}"
        cells[2] = r"\ourscell " + cells[2]
        row(out, r"\rowcolor{TransferBand}ExpansionRx " + endpoint,
            copied, n - copied - slots, slots, *cells)

with (dest / "expansion-risk.tex").open("w") as out:
    for method, label in [("external_mean", r"\rowcolor{AssayBand}Development mean"),
                          ("calibration_mean", r"\rowcolor{AssayBand}Calibration mean"),
                          ("similarity", r"\rowcolor{ControlBand}Lower similarity"),
                          ("aq_history", r"\rowcolor{ControlBand}External history"),
                          ("local_history", r"\rowcolor{MethodWash}\ourrule{Local history}")]:
        cells = []
        for prop, _ in properties:
            for metric in ("mean_risk", "roc_auc", "brier"):
                value = risk[prop, method][metric]
                if not value:
                    cells.append("--")
                    continue
                displayed = f"{float(value):.4f}"
                if metric in ("roc_auc", "brier"):
                    scores = [float(r[metric]) for (p, _), r in risk.items() if p == prop and r[metric]]
                    ranking = sorted(set(scores), reverse=metric == "roc_auc")
                    if float(value) == ranking[0]:
                        displayed = bold(displayed)
                    elif float(value) == ranking[1]:
                        displayed = r"\underline{" + displayed + "}"
                cells.append(displayed)
        row(out, label, *cells)

with (dest / "expansion-mae.tex").open("w") as out:
    for prop, label in properties:
        for model, name in models:
            cells = []
            for strategy in ("anchors", "similarity", "similarity_measured", "aq_history",
                             "aq_history_measured", "local_history", "local_history_measured",
                             "shuffle", "shuffle_measured"):
                cells.append(float(downstream[prop, model, strategy]["mae"]))
            band = "AssayBand" if prop == "KSOL" else "TransferBand"
            best, second = sorted(set(cells))[:2]
            formatted = [f"{v:.4f}" for v in cells]
            for i, value in enumerate(cells):
                if value == best:
                    formatted[i] = bold(formatted[i])
                elif value == second:
                    formatted[i] = r"\underline{" + formatted[i] + "}"
            for col in (5, 6):
                formatted[col] = r"\ourscell " + formatted[col]
            row(out, r"\rowcolor{" + band + "}" + label, name, *formatted)

with (dest.parent / "figures/source/expansion-data.tex").open("w") as out:
    for i, (prop, label) in enumerate(properties):
        for j, (model, name) in enumerate(models):
            y = 3 - 2 * i - j
            a = decision[prop, "10", ("aq_history", "local_history")[j]]
            b = downstream[prop, model, "local_history"]
            a_label = ("External", "Local")[j]
            print(r"\riskrow{%s}{%s}{%s}{%s}" % (y, label, a_label, j)
                  + interval(a, ["delta", "low", "high"], 100), file=out)
            controls = ["vs_similarity", "vs_same_requests"]
            print(r"\maerow{%s}{%s}{%s}" % (y, label, name)
                  + interval(b, [key + suffix for key in controls for suffix in ("", "_lo", "_hi")]),
                  file=out)
