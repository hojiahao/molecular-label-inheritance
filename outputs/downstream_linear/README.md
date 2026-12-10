# Linear fingerprint model on the archived five folds

Run from the project root with the pinned NumPy and RDKit versions.

    OPENBLAS_NUM_THREADS=2 python src/downstream_linear.py

The exploratory specification is in protocol/downstream_linear.md. The split, numeric outcomes and accepted recipients are read directly from outputs/downstream_solubility/. summary.csv compares six training sets using a common ridge objective. predictions.csv preserves one out-of-fold prediction per molecule for every training set. Interval estimates resample scaffolds with predictions fixed. They condition on this sample, the fitted models and the frozen allocation.
