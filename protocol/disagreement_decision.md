# Selecting a label-copy rule after independent measurement

The original study fixed the draw and its interval before the public search. This addendum specifies how that interval will guide a selection decision. It was written after the archived assay, the public searches and the earlier masked point-value example were known. At the time of writing the 200-pair random sample had zero eligible independent pair outcomes. This is a pre-readout analysis plan for that sample.

## Scope and decision

The unit is a selected pair in the original AID 1996 panel. History and similarity each admit 7,708 pairs. Lower error is preferable at this retention. A copy is wrong if the two comparable molar concentrations differ strictly more than tenfold. With X and Y actual errors among the unresolved history-only and similarity-only pairs, the full difference in numbers of errors is D = −139 + X − Y. Both original error rates use the same denominator, 7,708. The estimand concerns this panel and assumes that the original definite outcomes are reproducible and the independent measurements adjudicate the same property under comparable conditions.

Release one final analysis at administrative closure of the fixed 100 + 100 draw. Close after a disposition exists for all pairs, including failed, unavailable and inconclusive readings. Record the planned closure window or completion criterion before unblinding any comparative outcomes. Do not repeatedly look for a favorable stopping point. If no rule has been deployed yet, record the prespecified default with the receiving pipeline before reading the results. 

1. Apply the eligibility and measurement rules in `disagreement_external.md` and `disagreement_draw.md`. Two eligible readings from the same independent assay are required for each primary pair. A limit determines an outcome only when its whole admissible range gives that outcome. Preserve conflicts, missingness, protocol or material mismatch, and threshold-straddling limits as unresolved, with the reason available under the evidence reference. Retain repeat observations and return the blinded laboratory records.
2. For each stratum invert the two hypergeometric tails, each at 0.0125. For unresolved sample members take the union over admissible sample counts. If [Lh,Uh] and [Ls,Us] bound the total stratum errors, the decision interval in counts is [−139+Lh−Us,−139+Uh−Ls]. The four tail error probabilities sum to at most 0.05. This is design uncertainty over the original random pair draw conditional on its fixed underlying outcomes. Uncertainty about whether the assays agree is an additional scientific limitation.
3. If the upper limit is strictly negative, select the history rule for this comparison. If the lower limit is strictly positive, select similarity. An interval touching or spanning zero leaves the existing choice in place. A retained default does not establish equivalence. A missing outcome can still leave a decisive interval when the remaining evidence suffices. The Horvitz–Thompson point estimate is released only if all pairs have a definite outcome.
4. To document actual use in a data pipeline, record its prespecified default, final input and output digests, chosen rule, retained-pair manifest and whether that manifest changed. A computed choice is evidence about the archived panel. Claims about downstream accuracy or a new campaign require that application's own independently measured outcomes.

## Inputs, commands and outputs

Run from the experiment root using Python 3. The decision reader uses the standard library and verifies the hashes of the archived sample and counts. Before closure its decision is `await_final_readout`.

```sh
python3 src/disagreement_decision.py
python3 src/disagreement_decision.py --frontier
python3 src/disagreement_decision.py --adjudications adjudicated-pairs.csv --closed
python3 src/disagreement_decision.py --adjudications adjudicated-pairs.csv --closed --current-policy similarity --selection-manifest selected-pairs.csv
python3 src/check_disagreement_decision.py
```

The final return uses the original `pair_id,outcome,evidence` columns. Provide a traceable evidence identifier for confirmed outcomes and a reason record for unresolved outcomes. All 200 pairs must have a disposition at the single decision readout. The returned JSON contains the source checksum and conditional inference. Save it with the closed return. The complete-outcome frontier is a planning table. Given the eventual history error count, the two columns give the largest similarity count supporting similarity and the smallest supporting history. A blank endpoint means that direction cannot win at that history count. These hypothetical counts are design quantities.

Archive paths within `outputs/disagreement_decision/` are `pending.json` for the current pre-readout result, `hypothetical_complete_readouts.csv` for the frontier, `verification.json` for synthetic checks and `SHA256SUMS` for the local protocol and implementation freeze. No independent laboratory campaign has yet supplied adjudications.

The optional manifest export takes the receiving pipeline's registered incumbent as input. The example command assumes it uses similarity. The output gives the 7,708 pair IDs retained by the final rule and reports the number added and removed relative to the incumbent. Keep the output as a selection record. Generating numerical training labels for a parent with a censored reading requires a separate treatment of its limit.
