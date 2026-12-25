# Using the three-way edit selector

From the root of the artifact, run the command below with Python 3.10 or later. The command uses the Python standard library. The calibration model and the batch of candidate edits are its only data inputs.

```sh
python3 src/route_edits.py examples/route-edits/calibration.json examples/route-edits/candidates.csv --property logD --source AstraZeneca --budget-pct 10 --output routed.csv
```

The supplied example contains 171 real, endpoint-disjoint edits from the AstraZeneca octanol/water logD assay at pH 7.4. Each input row gives a measured parent identifier and logD value, the recipient identifier, both fragment labels, the common scaffold and structural similarity. The recipient value is withheld. The structural screen, including the single-cut and shared scaffold restrictions, is performed upstream. Supply batches with the same structural eligibility and a single measurement source. Fields recording recipient properties, errors or actions are rejected by the reader. The numerical label already uses log units.

1. The selector withholds edits outside the 60% most similar pairs.
2. It prioritizes the shortlisted edits by historical frequencies of substitutions exceeding one log unit of error. It sends the highest priorities to the measurement queue, up to the percentage of the *whole eligible batch* provided by the caller. Both shortlist and queue capacities round down.
3. The remaining shortlisted edits inherit the parent label. Output lists the action, copied value if one was assigned, molecular IDs and historical score. Ties are deterministic. That score is a historical estimate used for ordering and has no guarantee of calibration for future recipients.

The sample command yields 85 COPY, 69 WITHHOLD and 17 MEASURE. It reproduces the 171 archived local-history actions and priorities from the manuscript's 10% comparison. The first recipient with each action is shown below. Values refer to the source's measured parent for a copied label.

| Parent | Recipient | Action | Value added |
|---|---|---|---|
| ACHAGBFZZOHGJZ | XWTMTWASFBCEMU | COPY | 3.12 |
| AFEDHDLLXVXFNK | UCAMAKXQBMFBLP | WITHHOLD | |
| ASROBFZJWMKUSD | GXDQNCBLCCWUMQ | MEASURE | |

The calibration JSON stores summed historical counts per unordered substitution as [fragment A, fragment B, within tolerance, outside tolerance]. External counts exclude every molecular identity in the target panel. Local counts come from resolved pairs on separate scaffolds within the named property and assay. This example is calibrated on the source named above. To adapt to another assay, supply counts from its historical calibration set and use the matching source and property identifiers. Preserve the one-log-unit threshold and ensure target identities are held out. To regenerate the example inputs and counts from the larger review artifact, run `python3 examples/route-edits/export.py`. The routing executable runs on the precomputed inputs and never opens archived outcomes. A MEASURE result is a request for a future measurement.
