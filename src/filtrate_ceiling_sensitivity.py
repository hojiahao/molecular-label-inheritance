"""Post hoc dose-limited endpoint sensitivity for the original Sanford--Burnham assay."""
from fractions import Fraction
from disagreement_cap import ROOT, OUT, rows, save, error_bounds, fit_assignment, candidate_values


def main():
    selection = rows(OUT / "source_ranking/censored_selection.csv")
    pairs = [(r["parent"], r["child"], int(r["transform_history"]) - int(r["similarity"]))
             for r in selection if r["transform_history"] != r["similarity"]]
    keys = {i for a, b, _ in pairs for i in (a, b)}
    dose = Fraction(200)
    source = {r["PUBCHEM_SID"]: r for r in rows(ROOT / "data/raw/pubchem1996/AID1996.csv")
              if r["PUBCHEM_RESULT_TAG"].isdigit()}
    endpoints = {}
    for record in rows(OUT / "source_extension/endpoints.csv"):
        identity = record["identity"]
        if identity not in keys:
            continue
        deposited = source[record["sid"]]
        assert Fraction(deposited["Test Concentration_1"]) == dose
        assert not deposited["Test Concentration_2"] or Fraction(deposited["Test Concentration_2"]) == dose
        molar_uM = 1000 * Fraction(deposited["Solubility at pH 7.4_Mean"]) / Fraction(record["mw_g_mol"])
        endpoints[identity] = (molar_uM, deposited["Solubility at pH 7.4_Qualifier_Mean"] or "=")
    assert len(pairs) == 6352 and set(endpoints) == keys
    assert all(value < dose for value, _ in endpoints.values())
    output_dir = OUT / "disagreement_cap"
    summary = []
    witness = []
    # The physical dose is relevant only if the estimand is the concentration in the well.
    # Intrinsic solubility in a preparation with excess material can exceed the nominal dose.
    for factor in (3, 5, 10, None):
        ranges, grid = {}, {}
        for key, (bound, qualifier) in endpoints.items():
            if qualifier == ">":
                maximum = min(dose, factor * bound) if factor else dose
                effective_factor = maximum / bound
                ranges[key] = (bound, maximum, True, False)
            elif qualifier == "<":
                # Zero is an open endpoint when the lower reporting limit is unrestricted.
                effective_factor = Fraction(factor or 1000)
                ranges[key] = ((bound / factor if factor else Fraction(0)), bound, not factor, True)
            else:
                effective_factor = Fraction(1)
                ranges[key] = (bound, bound, False, False)
            grid[key] = candidate_values(bound, qualifier, effective_factor)
        low = high = 0
        for a, b, arm in pairs:
            certain, possible = error_bounds(ranges[a], ranges[b])
            low += certain if arm == 1 else -possible
            high += possible if arm == 1 else -certain
        left, left_state = fit_assignment(grid, pairs, -1)
        right, right_state = fit_assignment(grid, pairs, 1)
        assert low <= left <= right <= high
        summary.append(dict(factor=factor or "uncapped_lower", max_filtrate_uM=200,
                            outer_lower=low, feasible_lower=left, feasible_upper=right,
                            outer_upper=high, kept_per_rule=7708, screened_exclusive_pairs=len(pairs)))
        for key, (_, qualifier) in sorted(endpoints.items()):
            if qualifier != "=":
                witness.append(dict(factor=factor or "uncapped_lower", identity=key,
                                    lower_witness_uM=str(grid[key][left_state[key]]),
                                    upper_witness_uM=str(grid[key][right_state[key]])))
    save(output_dir / "filtrate_sensitivity.csv", summary)
    save(output_dir / "filtrate_witness.csv", witness)
    print(summary)


if __name__ == "__main__":
    main()
