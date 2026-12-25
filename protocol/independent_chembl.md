# Publication-held-out kinetic-solubility panel

This retrospective application uses [ChEMBL release 37](https://www.ebi.ac.uk/chembl/).
The study previously queried the same records to check identities for a
separate remeasurement question. They have not supplied policy training,
policy selection, or previous label-release results. This is the first
release analysis of these observations. The split and inclusion rules below
are specified before calculating the panel's release results. This is neither
a prospective assay nor an externally preregistered study.

The source is the case-insensitive assay-description search for
`kinetic solubility` by `src/remeasure_chembl_fetch.py`. The archived 31
activity pages contain 11,141 activity records for 1,062 assays. The compact
activity extract retains IDs, structures, units, qualifiers and quality
flags. It and the ChEMBL-derived data are distributed under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Changes
include column selection, molecular standardization, conversion to log
molar concentrations, exclusion, pair matching and splitting.

* Use positive, unflagged standard solubilities with relation `=` in nM or
  µg/mL. Convert those units to mol/L by division by 10⁹ or by 1,000 times
  the molecular weight in g/mol. For a given assay and connectivity block,
  exclude conflicting values, ambiguous isomers or mixed exact/qualified
  records. Keep the lowest activity ID among identical replicates.
* Exclude connectivity blocks and Murcko scaffolds in the earlier solubility
  pair table, raw AstraZeneca solubility panel and the retained AstraZeneca
  log D, ExpansionRx and Sanford–Burnham endpoint tables. Use the original
  single-cut, same-scaffold rule and chiral Morgan similarity ≥0.70.
  Form pairs only **within an assay**. When an edge occurs under multiple
  conditions, choose its assay by deterministic hash of the two IDs and
  assay ID. Match once globally with the existing endpoint-disjoint hash
  algorithm and assign the lower connectivity ID as parent. The error
  event is a concentration ratio strictly above ten.
* Connect documents to their represented scaffolds in the matched pairs.
  Keep each connected component together. Apply the original
  `split-v1` scaffold hash to the lexicographically smallest scaffold
  in the component, residues 0–3 for calibration and 4–9 for test.
  The inference unit is a heterogeneous panel of within-assay pairs.
  Assays have varying protocols. A pooled result does not identify an effect
  at a fixed pH or performance in each individual laboratory.

Run `python3 -B src/independent_chembl.py --raw data/raw/remeasure_chembl`
to regenerate the compact extract and the prior-cohort exclusion index from
the archived pages and complete cohort tables. The raw rebuild requires the
original release-37 snapshot, since new live API queries can change the
returned records.

Run `python3 -B src/independent_chembl.py --check` to reproduce matching,
split membership, pair labels and overlap checks from the compact extract,
`outputs/pairs.csv` and `prior_fingerprints.txt.gz`. The latter contains
the sorted, unique SHA-256 digests of `identity|<connectivity block>` and
`scaffold|<nonempty scaffold>`. It contains no previous activity values.
When all the original cohort tables are present, the check also rebuilds
the exclusion index and compares the bytes. The audit file records both
uncompressed digests and the SHA-256 of the final CSV.
