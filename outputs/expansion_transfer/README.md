# Independent property measurements from ExpansionRx

The external history uses 2,264 prior pairs after excluding all identities and scaffolds in the new cohort. Local history adds 596 calibration pairs for kinetic solubility and 592 for logD. The remaining test sets contain 880 and 890 nonoverlapping pairs within each property. At a 10% measurement budget the selector using local history made 70 errors in 440 solubility copies and 104 in 445 logD copies. Similarity priority made 103 and 137 on identical budgets. The historical measurements cover one new source, with different amounts of overlap across properties. [Protocol and units](../../protocol/expansion_transfer.md) · [Data provenance](../../data/SOURCES.md) · [Risk scores](../../outputs/expansion_transfer/risk.csv) · [Paired comparisons](../../outputs/expansion_transfer/budget.csv)

For equal numbers of copies and requested labels, local history improved held-out prediction over similarity for both endpoints and predictors. When the requests were held fixed, omitting the copies lowered the point estimate of mean absolute error for all four local-history comparisons. The three other paired intervals for this last contrast include zero, while ridge regression on logD incurred 0.111 additional units of mean absolute error with copying. [Out-of-fold results and intervals](../../outputs/expansion_transfer/downstream.csv)

The archived run used Python 3.10.12, RDKit 2025.09.6 and NumPy 2.2.6. Run from the repository root using the supplied data extract. The extraction command `python3 src/expansion_extract.py` optionally refreshes the four raw columns from the provider's hash-checked release.

```sh
export OPENBLAS_NUM_THREADS=4
python3 src/expansion_panel.py
python3 src/expansion_budget.py
python3 src/expansion_prediction.py
python3 src/expansion_verify.py
```

The final command reconstructs every action with the original selector and checks the held-out predictions against archived values. The run and audit manifests record the inputs, software versions, output checksums and code hashes. [Run](../../outputs/expansion_transfer/run.json) · [Audit](../../outputs/expansion_transfer/audit.json)
