# Molecular Label Inheritance

This Python toolkit evaluates when an edited molecule can inherit a measured property from its parent. It ranks molecular pairs by structural similarity, substitution history or predicted property changes. It then reveals the measured values and compares errors at the same number of copied labels.

The solubility audit counts a copy as an error when the two concentrations differ by more than a factor of ten. For measurements reported only as upper or lower limits, it tracks which errors can be determined from those limits. A separate analysis evaluates logD at pH 7.4.

## Quick start

Run the following from the repository root with Python 3. The replay and tests use the standard library and the included data.

```sh
python3 src/disagreement_decision_replay.py
python3 src/test_disagreement_decision_replay.py
```

The replay masks selected readings from 7,672 measured pairs and calculates how often a follow-up sample would identify the better ranking rule. It writes four combinations of reporting window and sample size to [decision_probabilities.csv](outputs/disagreement_decision_replay/decision_probabilities.csv). The [replay guide](outputs/disagreement_decision_replay/README.md) explains the probability columns and expected results.

## Check the archived measurement and prediction runs

The [ExpansionRx protocol](protocol/expansion_transfer.md) records the frozen
split. [Calibrated comparisons](outputs/calibrated_pairs/) reuse the same
local labels for each supervised rule. [Weighted prediction](outputs/weighted_downstream/)
and [D-MPNN predictions](outputs/chemprop_queue/) hold the measurement requests
fixed when comparing measured labels, copies and risk-weighted copies.
[Low-data runs](outputs/chemprop_few/) use separate training sizes.

Run the read-only checks on an unchanged checkout before regenerating files.

```sh
sha256sum --quiet -c EXPERIMENT-SHA256SUMS
python3 -B src/review_replay.py
python3 -B src/chemprop_queue.py --check
python3 -B src/chemprop_queue.py --burnham --check
python3 -B src/finite_batch_audit.py --check
python3 -B src/partial_release.py --check
```

The last two commands replay exact finite-batch audits. The
[partial release study](protocol/partial_release.md) is retrospective. Its
bound covers the joint event of releasing labels and exceeding the error
ceiling under a fixed design. It does not condition on release.

Use [CPU model dependencies](requirements-review.txt) for the supervised
comparisons. Install the [Chemprop dependencies](requirements-chemprop.txt)
in a separate CUDA environment, following the training script's instructions.

## Install the analysis environment

The full CPU analysis used Python 3.12.13, RDKit 2025.09.6 and NumPy 2.5.5. On a POSIX system, create an isolated environment and install the [dependencies](requirements.txt).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
```

## Reproduce the ranking comparison

To rerun the solubility comparison offline, start with the archived pair files in `outputs/`. The first command checks the baseline counts and paired intervals before writing rankings. The remaining commands evaluate one-sided measurements and fit a kernel regression model to absolute solubility changes.

```sh
python src/source_ranking.py --extension outputs/source_extension/pairs.csv
python src/censored_ranking.py
python src/censored_witnesses.py
python src/direct_pair.py
```

See [pair-level decisions](outputs/source_ranking/direct_pair_cases.csv), [equal-budget comparisons](outputs/source_ranking/direct_pair_half.csv) and the [run manifest](outputs/source_ranking/run.json). Rerunning the commands replaces the corresponding files under `outputs/`.

## Rebuild the input pairs

The fetchers verify local snapshots and download missing records. Rebuilding the Sanford–Burnham panel requires network access to PubChem BioAssay 1996.

```sh
python src/fetch.py
python src/fetch_chembl.py
python src/audit.py
python src/fetch_pubchem1996.py
python src/pubchem1996_records.py
python src/pubchem1996_pairs.py
python src/pubchem1996_summary.py
```

[Data sources and attribution](data/SOURCES.md) lists the providers, accessions, licensing terms and checksums. The [analysis protocols](protocol/) document eligibility criteria, train/test splits and uncertainty estimates.

## Additional analyses

- [Risk versus coverage](outputs/external_risk_coverage/README.md) compares rules as the fraction of accepted edits changes.
- [LogD transfer](outputs/logd/README.md) evaluates whether substitution history carries over to another property.
- [Edit replay](outputs/generated_replay/README.md) checks proposed molecules against withheld measurements.
- [Nearest-neighbor regression](outputs/downstream_solubility/README.md) and [ridge regression](outputs/downstream_linear/README.md) measure how copied labels affect prediction on held-out scaffolds.
