# Training with copied labels on a held-out scaffold test

This exploratory five-fold replay uses the previously examined external Sanford–Burnham point-reading panel. Each of the 10,077 molecules from its screened pairs is tested once on its held-out scaffold. The predictor is a fixed five-neighbor regression on molecular fingerprints. At equal augmentation budgets we compare three copy rules on unseen test scaffolds. For both ranked rules, a matched control supplies the recipients' measurements.

The mean absolute errors in log10 mol/L were 0.50875 (anchors alone), 0.51128 (copy by similarity), 0.51139 (copy by substitution history) and 0.51463 (hash-selected copies). Supplying the selected recipients' measurements gave 0.50669 and 0.50614 for similarity and history. Paired 95% intervals for both ranked copy rules relative to anchors cover zero. Unresolved products and other assays are outside this test.

- [Protocol and split](../../protocol/downstream_solubility.md)
- [Summary and paired scaffold intervals](summary.csv)
- [Per-fold training and test counts](folds.csv)
- [Every test prediction](predictions.csv)
- [Each fold's nominated and selected training edits](selections.csv)

Reproduce from the project root with the declared environment using `OPENBLAS_NUM_THREADS=1 python src/downstream_solubility.py`. Files in the source_extension and source_ranking directories are the frozen inputs. Predictions are held fixed when resampling scaffolds. The interval measures test-set uncertainty for these fitted models.
