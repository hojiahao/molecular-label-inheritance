"""Bound risks of fixed selectors when a solubility endpoint has a one-sided limit."""
import csv
import math
from collections import Counter

from audit import OUT
from pubchem1996_pairs import PANEL
from source_ranking import LEARNED, fitted_scores, pair_key, projected, read, write
from uncertainty import ordering


def main():
    source = OUT / "source_extension"
    dest = OUT / "source_ranking"
    train = [r for r in read(OUT / "pairs.csv") if r["split"] == "dev"]
    edits = {(r["parent"], r["child"]): (r["parent_fragment"], r["child_fragment"])
             for r in read(source / "accepted_edits.csv")}
    with (source / "endpoints.csv").open() as f:
        smiles = {r["identity"]: r["smiles"] for r in csv.DictReader(f)}
    rows, outcomes = [], {}
    with (source / "interval_pairs.csv").open() as f:
        for r in csv.DictReader(f):
            if float(r["similarity"]) < 0.70:
                continue
            a, b = r["parent"], r["child"]
            left, right = edits[a, b]
            rows.append(dict(panel=PANEL, scaffold=r["scaffold"], parent=a, child=b,
                             parent_smiles=smiles[a], child_smiles=smiles[b],
                             parent_fragment=left, child_fragment=right, similarity=r["similarity"]))
            outcomes[PANEL, a, b] = r["outcome_at_1"]
    assert len(edits) == len(rows) == len(outcomes)
    scores = fitted_scores(train, projected(rows))
    for r in rows:
        r["rank_similarity"] = -float(r["similarity"])
        r.update({"rank_" + key: value for key, value in scores[pair_key(r)].items()})
    k = math.ceil(len(rows) / 2)
    methods = ["similarity", *LEARNED]
    retained = {m: {pair_key(rows[i]) for i in ordering(rows, m)[:k]} for m in methods}
    statuses = {v for v in outcomes.values()}
    assert statuses <= {"error", "within", "unresolved"}
    reference = retained["similarity"]

    def counts(keys):
        return Counter(outcomes[key] for key in keys)

    bounds = []
    for method, selected in retained.items():
        c = counts(selected)
        plus, minus = counts(selected - reference), counts(reference - selected)
        d_low = plus["error"] - minus["error"] - minus["unresolved"]
        d_high = plus["error"] + plus["unresolved"] - minus["error"]
        assert d_low <= d_high
        bounds.append(dict(panel=PANEL, method=method, screened=len(rows), kept=k,
                           definite_errors=c["error"], definite_within=c["within"],
                           unresolved=c["unresolved"], risk_lower=c["error"] / k,
                           risk_upper=(c["error"] + c["unresolved"]) / k,
                           overlap_similarity=len(reference & selected),
                           exclusive_errors=plus["error"], exclusive_unresolved=plus["unresolved"],
                           similarity_exclusive_errors=minus["error"],
                           similarity_exclusive_unresolved=minus["unresolved"],
                           risk_difference_lower=d_low / k, risk_difference_upper=d_high / k))
    # Record the outcome after scoring so each pair's contribution can be audited.
    cases = []
    for r in rows:
        key = pair_key(r)
        case = dict(parent=r["parent"], child=r["child"], outcome=outcomes[key])
        case.update({m: int(key in retained[m]) for m in methods})
        cases.append(case)
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "censored_half.csv", bounds)
    write(dest / "censored_selection.csv", cases)


if __name__ == "__main__":
    main()
