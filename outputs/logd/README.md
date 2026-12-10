# Copying a measured octanol/water logD at pH 7.4

AstraZeneca measured the octan-1-ol/water distribution coefficient using a shake-flask assay at pH 7.4. The experimental range was −1.5 to 4.5 logD units. A difference of more than one logD unit corresponds to a greater than tenfold difference in the observed distribution coefficient. The endpoint has its own tolerance and denominator. AstraZeneca deposited these measurements and its previously analyzed solubility assay in the same document. [Wenlock and Tomkinson data deposition](https://doi.org/10.6019/CHEMBL3301361) · [ChEMBL assay CHEMBL3301363](https://www.ebi.ac.uk/chembl/explore/assay/CHEMBL3301363) · [Wenlock et al., shake-flask method](https://doi.org/10.1177/1087057110396372)

## Record qualification and analysis lock

The first local protocol required an explicit equality sign. All 4,200 ChEMBL 37 values are numeric with blank standard relations, so the literal cohort contained zero records. Before constructing pairs we documented an amendment accepting unqualified values strictly inside the assay range when the same decimal value and ChEMBL molecule ID or canonical isomeric structure occur in the official MoleculeNet release. These two sources distribute the same measurements. All other rules were already fixed. [First local lock](../../protocol/logd.md) · [Pre-pair amendment](../../protocol/logd_numeric.md) · [Source snapshots](../../data/raw/logd/manifest.json) · [MoleculeNet](https://doi.org/10.1039/C7SC02664A)

Of the 4,200 ChEMBL activity rows, 3,999 distinct molecular identities qualified. Ordered exclusions assigned 172 rows to ambiguous isomeric forms, 12 to ineligible chemistry or empty scaffolds, five to the range check and 12 to a missing MoleculeNet match. Each qualifying identity contributed one measurement. The data support estimation of disagreement between measured analogues; these rows supply no independent same-molecule replicates for estimating the assay's measurement noise. [Activity decisions](record_decisions.csv) · [Endpoint values and source identifiers](endpoints.csv)

The primary population excludes 201 of the 3,999 identities found in any raw AqSolDB A–F development file, including seven paired training identities. Of the remaining 3,798 eligible molecules, 1,279 participated in a screened pair. Of those 1,279, 386 appear in the earlier AstraZeneca solubility source, 17 in the Sanford–Burnham source, four in the BigSolDB water records and three in the Biogen source. Source memberships overlap. A total of 405 screened identities appear in at least one earlier panel, touching 785 of 1,746 pairs. A second analysis removes every identity in any earlier raw panel. [Counts by source](overlap.csv)

## Measured disagreement

The structural screen requires a shared nonempty Murcko scaffold and single-cut core, limited fragment size and a chiral Morgan Tanimoto similarity of at least 0.70. Each unordered pair contributes once. The primary difference criterion is strict. Intervals below are pointwise 95% percentiles from 2,000 resamples of entire shared-endpoint components, conditional on available scaffolds, measured molecules and fitted scores. No prospective precision or superiority target was set. [Frozen chemical rules](../../protocol/logd.md) · [All tolerance and coverage results, including scaffold intervals](risk.csv)

| Population | Local edit candidates | Passed screen | Endpoints / components / scaffolds | Above one logD unit | Risk, component interval |
|---|---:|---:|---:|---:|---:|
| Development identities excluded | 2,370 | 1,746 | 1,279 / 341 / 296 | 296 | 16.95% [13.75%, 19.95%] |
| All earlier source identities excluded | 1,312 | 961 | 781 / 231 / 191 | 173 | 18.00% [13.96%, 22.08%] |

At tolerances 0.5 and 1.5, the primary counts are 791/1,746 (45.30%) and 108/1,746 (6.19%). The corresponding counts in the more restrictive population are 450/961 (46.83%) and 68/961 (7.08%). Greedy matching by descending structural similarity, allowing each molecule in at most one pair, gives 81/538 (15.06%) and 49/333 (14.71%) above one logD unit in these two populations. [Disjoint-endpoint matching](greedy_pairs.csv)

## Ranking at equal coverage

The transferred rule scores unordered fragment substitutions using historical one-log-unit **solubility** errors on all 2,279 AqSolDB A–F development pairs. Five global-rate pseudo-observations smooth each edit estimate. A previously unseen edit receives the training mean. For the within-logD comparison, a fixed scaffold hash assigned 1,319 candidate pairs on 183 scaffolds to training. Its 763 screened test pairs occupy 145 other scaffolds and share zero endpoint identities with those training pairs. At half coverage, the following table reports errors/retained pairs with the same denominator for each method. [Paired comparisons across all budgets](paired_differences.csv) · [Rank and endpoint values for each pair](ranked_cases.csv)

| Population | Structural similarity | Solubility history | LogD history | Solubility history minus similarity, percentage points |
|---|---:|---:|---:|---:|
| Development identities excluded | 128/873 | 89/873 | — | −4.47 [−7.19, −2.44] |
| All earlier source identities excluded | 71/481 | 57/481 | — | −2.91 [−6.51, −0.44] |
| Within-logD scaffold holdout | 56/382 | 29/382 | 22/382 | −7.07 [−10.84, −2.59] |

On the common scaffold holdout, logD history minus solubility history was −1.83 percentage points [−5.46, +0.30]. The data here cover one depositor and one endpoint-specific protocol. The degree of disagreement in another property or a new laboratory requires its own measurements.

## Reproduce

From the study root, run the following with the Python 3.12 environment containing the pinned RDKit and NumPy versions. The identity table is a temporary deterministic intermediate compiled from the archived raw study sources. The last command verifies the deposited outputs and source snapshots.

```bash
.venv/bin/python src/fetch_logd.py
.venv/bin/python src/logd_identity.py /tmp/logd-prior-identities.csv
.venv/bin/python src/logd_records.py /tmp/logd-prior-identities.csv
.venv/bin/python src/logd_analysis.py
sha256sum --check outputs/logd/sha256sums.txt
```

The ChEMBL snapshot and data-derived tables here are adaptations of AstraZeneca data deposited by Mark Wenlock and Nicholas Tomkinson in ChEMBL and are redistributed under CC BY-SA 3.0. MoleculeNet/DeepChem provides the numeric cross-check. The snapshot manifest identifies source URLs and SHA-256 digests. The run manifest includes input and protocol digests, library versions, resampling parameters and the scaffold split. [ChEMBL database](https://doi.org/10.1093/nar/gkad1004) · [ChEMBL licensing FAQ](https://chembl.gitbook.io/chembl-interface-documentation/frequently-asked-questions/general-questions) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) · [MoleculeNet release used](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv) · [Run manifest](run.json)
