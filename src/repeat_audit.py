"""Independent-publication agreement for identical water-solubility records on development identities."""

import math
import statistics
from collections import defaultdict
from itertools import combinations

from audit import OUT, read, write
from chemistry import structure
import csv


def main():
    with (OUT / "pairs.csv").open() as file:
        development = {
            r[end]
            for r in csv.DictReader(file)
            if r["split"] == "dev"
            for end in ("parent", "child")
        }
    method = {r["doi"]: r for r in read("BigSolDBv2.2_methods.csv")}
    forms = defaultdict(list)
    for r in read("BigSolDBv2.2_solid_forms.csv"):
        forms[r["doi"], r["CAS"], r["solid_form_label"]].append(r)
    groups = defaultdict(lambda: defaultdict(list))
    for r in read("BigSolDBv2.2.csv"):
        if r["SMILES_Solvent"] != "O" or r["Solvent"].lower() != "water" or not r["LogS(mol/L)"]:
            continue
        x = float(r["LogS(mol/L)"])
        st = structure(r["SMILES_Solute"])
        if not st or st[0] not in development or not math.isfinite(x):
            continue
        doi = r["Source"]
        m = method[doi]
        f = forms[doi, r["CAS"], r["solid_form_label"]]
        if (
            m["solubility_type"] != "equilibrium"
            or not m["method"].endswith("_static")
            or len(f) != 1
            or f[0]["phase_change_observed"] not in {"none", "not_checked"}
        ):
            continue
        # A named solid phase in one article is not assumed equivalent to another article's local name.
        if r["solid_form_label"]:
            continue
        k = (st[0], st[1], r["CAS"], float(r["Temperature_K"]), m["method"], f[0]["solid_form"])
        groups[k][doi].append(x)
    by_molecule = defaultdict(list)
    for (key, smi, cas, t, method, form), sources in groups.items():
        for a, b in combinations(sorted(sources), 2):
            va, vb = statistics.median(sources[a]), statistics.median(sources[b])
            by_molecule[key].append(
                (
                    abs(t - 298.15),
                    t,
                    a,
                    b,
                    dict(
                        key=key,
                        CAS=cas,
                        smiles=smi,
                        temperature_K=t,
                        method=method,
                        reported_form_category=form,
                        source_1=a,
                        source_2=b,
                        logS_1=va,
                        logS_2=vb,
                        abs_delta=abs(va - vb),
                    ),
                )
            )
    selected = [min(rows, key=lambda x: x[:4])[4] for _, rows in sorted(by_molecule.items())]
    write("independent_publication_repeats.csv", selected)
    print("Repeat comparison count:", len(selected))
    if selected:
        print("Median discrepancy:", statistics.median(r["abs_delta"] for r in selected))
        print("Above tolerance:", sum(r["abs_delta"] > 1 for r in selected))


if __name__ == "__main__":
    main()
