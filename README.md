# When Can a Molecular Augmentation Inherit Its Label?

Companion code and data for **When Can a Molecular Augmentation Inherit Its Label? Auditing Acceptance with Measured Property Pairs**, by Jiahao He. For each pair of measured molecules, the audit hides one reading, ranks the edit using the available information, then reveals the hidden reading. A copied solubility label counts as an error if the two measurements differ by more than tenfold.

| Assay with point readings | Pairs retained per rule | Errors from substitution history | Errors from similarity |
| --- | ---: | ---: | ---: |
| Sanford–Burnham | 3,836 | 325 | 376 |
| AstraZeneca | 393 | 81 | 72 |
| Biogen | 33 | 4 | 5 |

The table uses half of the matched pairs that passed the 0.70 fingerprint similarity cutoff in each panel. When one-sided Sanford–Burnham readings enter the analysis, two assignments consistent with the same limits give opposite rankings. The downstream evaluation tests whether copying labels helps predict solubility on 10,077 molecules held out by scaffold. [Pair selections and errors](outputs/source_ranking/direct_pair_cases.csv) · [Assignments consistent with the limits](outputs/source_ranking/censored_witnesses.csv) · [Five-neighbor results](outputs/downstream_solubility/summary.csv) · [Ridge results](outputs/downstream_linear/summary.csv)

## Reproduce the tables offline

Run from the repository root. These commands require only Python 3 and use the archived study outputs. The generated LaTeX tables are in `tables/`.

```sh
python3 tables/extract.py outputs
python3 tables/extract-logd.py outputs
python3 tables/extract-disagreement.py outputs
python3 tables/extract-decision-replay.py outputs
```

To recompute the masking experiment from archived point readings, run the following commands. The probability table integrates over all possible error counts in two samples drawn without replacement. [Analysis and expected results](outputs/disagreement_decision_replay/README.md)

```sh
python3 src/test_disagreement_decision_replay.py
python3 src/disagreement_decision_replay.py
```

## Rebuild the analyses

The original CPU environment used Python 3.12.13, RDKit 2025.09.6 and NumPy 2.5.5. The instructions below use a POSIX shell. The software versions and resampling seeds for each stage appear in its run manifest. [Environment](outputs/source_ranking/run.json) · [Sources, attribution and input checksums](data/SOURCES.md)

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
```

To recalculate the pair counts in the table above, reapply the archived rankings and check each point pair's error flag against its two measured log concentrations. This works offline after installation.

```sh
PYTHONPATH=src python -c 'from review_solubility import audit_pairs; audit_pairs()'
cat outputs/integrity_audit/equal_budget_rankings.csv
```

To rebuild from source records, run each stage in order. The PubChem fetcher downloads AID 1996 from the depositor record and checks three frozen file hashes. Subsequent stages reuse those files.

```sh
python src/fetch.py
python src/fetch_chembl.py
python src/audit.py
python src/ranking.py
python src/uncertainty.py
python src/repeat_audit.py
python src/kernel_sensitivity.py

python src/fetch_pubchem1996.py
python src/pubchem1996_records.py
python src/pubchem1996_pairs.py
python src/pubchem1996_summary.py
python src/source_ranking.py --extension outputs/source_extension/pairs.csv
python src/censored_ranking.py
python src/censored_witnesses.py
python src/direct_pair.py
python src/external_risk_coverage.py
python src/disagreement_cap.py
python src/filtrate_ceiling_sensitivity.py
python src/disagreement_masked_control.py
python src/disagreement_decision_replay.py
python src/assay_control.py
python src/downstream_solubility.py
python src/downstream_linear.py
```

The study also includes [generated proposals checked against held-out measurements](outputs/generated_replay/README.md), [pH 7.4 logD measurements](outputs/logd/README.md), and searches for independent measurements in [PubChem and published datasets](outputs/remeasure_public/README.md) and [ChEMBL and literature compilations](outputs/remeasure_chembl/README.md). The files in `outputs/disagreement_followup/` identify the pairs and sample in those searches. No prospective laboratory results are included. [Analysis protocols](protocol/)

## Rebuild the figures

The input extractors regenerate the data used by all three editable figures. Rendering uses pdfLaTeX with TikZ, PGFPlots, standalone, siunitx and the standard Times font packages.

```sh
python3 figures/source/plot-input.py outputs/thresholds.csv
python3 figures/source/risk-coverage-input.py outputs/external_risk_coverage/risk.csv
python3 figures/source/detection-limits-input.py outputs
cd figures/source
pdflatex -halt-on-error solubility-error-by-cutoff.tex
pdflatex -halt-on-error sanford-risk-coverage.tex
pdflatex -halt-on-error detection-limits.tex
```
