# Would a sample justify choosing a screening rule?

This retrospective audit uses the 7,672 Sanford–Burnham pairs with numerical readings for both molecules. The history and similarity rules each accepted 3,836 pairs and made 325 and 376 errors, respectively. The two masking windows, selector lists and held-back outcomes are those of `protocol/disagreement_masked_control.md`. Each window was computed using 25,891 measured molecules outside the comparison. Results condition on the resulting two finite panels. Every sampled pair in this exercise has a resolvable archived outcome.

For each mask, the published endpoints of already-resolved pairs give a known difference in the two exclusive error counts. In each exclusive arm we sum the randomization probabilities of all attainable error counts in a uniform draw without replacement. The two draws are independent under the sampling design even if some pairs share a molecule. We invert each marginal hypergeometric law with probability threshold 1/80 per tail. Combining opposite interval endpoints and adding the known difference gives at least 95% coverage of the difference under this design. A strictly negative interval favors history, a strictly positive interval favors similarity and every other result keeps the current policy. This evaluates decisions for the finite panel with its known measured outcomes. New independent assays may yield different readings.

| Artificial readable window | Samples per arm | Correct choice | Wrong choice | Inconclusive |
|---|---:|---:|---:|---:|
| 10th–90th percentiles | 100 | 46.92% | <0.001% | 53.08% |
| 10th–90th percentiles | 311 | >99.99% | 0% | <0.001% |
| 20th–80th percentiles | 100 | 2.71% | <0.001% | 97.29% |
| 20th–80th percentiles | 311 | 40.14% | <0.001% | 59.86% |

These are separate, fixed-sample designs. Choosing sample size after examining intermediate results would require a different inference procedure. No probability here estimates the chance of choosing the better rule on the unresolved real laboratory panel. Reproducing these design calculations requires only Python and the two archived source CSV files in `outputs/source_extension` and `outputs/source_ranking`.

```sh
python3 src/disagreement_decision_replay.py
python3 src/test_disagreement_decision_replay.py
```

`decision_probabilities.csv` includes the exact enumeration, reported to twelve significant digits. It also gives the probability of a correct point-estimate sign and the probability that the confidence interval covers the true error-count difference. The sign can favor the correct rule while the confidence interval still includes zero.
