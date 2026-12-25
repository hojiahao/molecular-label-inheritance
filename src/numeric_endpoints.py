"""Load the quantitative endpoint fields needed for the prediction audits."""
import csv

from assay_triage import OUT, read


def burnham_readouts():
    folder = OUT / "source_extension"
    if (folder / "endpoints.csv").exists():
        return read(folder / "endpoints.csv")

    # The anonymous archive includes the derived exact-pair table. Its
    # repeated endpoints must agree before either predictor can use them.
    records = {}
    with (folder / "pairs.csv").open(newline="") as stream:
        for pair in csv.DictReader(stream):
            for side in ("parent", "child"):
                key = pair[side]
                row = dict(identity=key, smiles=pair[side + "_smiles"],
                           scaffold=pair["scaffold"], qualifier="=", log_bound=pair[side + "_logs"])
                if records.setdefault(key, row) != row:
                    raise ValueError(f"Inconsistent quantitative record for {key}")
    return records.values()
