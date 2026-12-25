# Partial label release after a finite-batch audit

This exploratory replay asks how many copied labels a laboratory can issue
when it can defer part of its shortlist. The archived numerical endpoints,
outcomes and ranking comparisons were already available when this analysis
was designed. Each row is a decision rule for one fixed population.

## Decision and guarantee

Fix the score, shortlist, assay budget B, audit size m, core size C and error
ceiling q before seeing any recipient readings. Measure the B−m highest
risks. Of the R+m pairs left, place the C+m lowest risks in the audit pool.
Draw m uniformly without replacement from that pool. The C unaudited pairs
form the core. The other R−C pairs form a fringe in increasing score order.

Let U be the exact one-sided 95% hypergeometric upper count on the remaining
core errors, with the observed audit errors subtracted. Defer all copies if
U > qC. Otherwise release the core and the first

    d = min(R−C, floor((qC−U)/(1−q)))

fringe pairs. Whenever the bound covers, at most U+d of the C+d labels can
be wrong even if every extra label is wrong. Therefore the probability of
issuing any labels **and** exceeding q is at most 5% over the random audit.
The same covering event protects every admissible expansion, so the number
added may depend on the audit. This is the largest expansion justified by U
alone under unrestricted fringe errors. Picking C, m or the ranking after
seeing the audit needs separate protection. The guarantee applies to the
joint event for the current batch. Risk conditional on release can be higher.

## Equal-budget comparisons

The 60% similarity shortlist, 10% measurement budget and ranking are held
fixed within each comparison. The calibration choice uses five-fold
scaffold validation on earlier measurements. It selected pair LightGBM for
ExpansionRx solubility and logistic regression with history for log D.
We use the existing example ceiling of 20% and reserve half the measurement
budget (44 checks for both panels). Each cell reports the expected number of
labels issued over all possible audit draws, counting deferrals as zero.

| ExpansionRx | Assay slots | Entire pool or defer | Half-sized core only | Same core + expansion |
|---|---:|---:|---:|---:|
| Solubility | 88 | 36.82 | 152.13 | 163.06 |
| log D | 89 | 5.22 | 76.43 | 80.47 |

Most of the gain comes from concentrating the audit on a lower-risk pool.
The last two columns use exactly the same audit design and differ only in d.
Under expansion the expected numbers within tolerance are 151.04 and 71.05.
The probability of issuing any copies rises from 8.37% to 69.15% for
solubility and from 1.17% to 34.43% for log D. In the full-pool log D
comparison every release exceeds the ceiling, despite the small joint
probability. An analysis that reports only how often a rule issues labels
would miss that failure.

At the same 20% ceiling, neither smaller AstraZeneca panel can issue labels
with half its budget allocated to audit. On ExpansionRx a tighter 10%
ceiling reduces expected half-core-plus-expansion yield to 9.18 and 1.60.
No single core fraction dominated across ceilings. The replay uses archived
measurements and gives no prospective evidence about a new assay or the
effect of these releases on downstream prediction.

## Reproduction

Run `python3 -B src/partial_release.py --check` from the project root.
Inputs are `outputs/calibrated_pairs/{heldout,calibration_queue}.csv` and
`outputs/finite_batch_audit/summary.csv`. The exact count-weighted results in
`outputs/finite_batch_audit/partial_release.csv` cover four endpoints, three
ranking policies, four audit fractions, three core sizes and three ceilings.
Policies can select the same scorer. The 432 rows are comparisons on four
panels, with no independence assumption across designs. All probabilities
and expected counts are unconditional over draws within a row.
