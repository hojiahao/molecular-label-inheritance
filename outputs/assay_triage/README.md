# Three-way decisions with a measurement budget

Run these commands from the repository root.

Run `python3 src/assay_triage.py` to replay copying, rejecting and requesting measurements on four assay panels. Calibration and testing use separate scaffolds. The historical replay includes one-sided reports and keeps each molecule in at most one pair within each partition. The design is in `protocol/assay_triage.md`. The outputs in `outputs/assay_triage/` include each decision and the corresponding assay outcome. A request records which recipient the policy would send for measurement.

Run `python3 src/assay_triage_calibration.py` to isolate which measurement requests change when local calibration is added to the external prior. The paired identification bounds are in `outputs/assay_triage/local_vs_external.csv`.

The [standalone three-way edit selector](../../examples/route-edits/README.md) takes structural features, a measured parent, historical substitution counts and a measurement budget. It exports a CSV of COPY, WITHHOLD and MEASURE actions for a candidate batch.
