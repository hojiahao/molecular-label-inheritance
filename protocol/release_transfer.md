# Allocation and release on held-out solubility batches

This is a retrospective extension of partial_release.md. The archived
Sanford–Burnham (SB) readouts have been used in earlier training analyses.
ChEMBL supplies a separate publication-held-out panel (independent_chembl.md).
Neither is a new wet-lab experiment. The following rule is set before
computing the release yields on these batches.

* Score all pairs with the original pair LightGBM trained only on the
  596 ExpansionRx solubility calibration pairs. No endpoint labels from
  either destination enter the risk scorer. Use numerical pairs only.
  Exclude SB molecules and scaffolds seen in the ExpansionRx pair tables
  or either AstraZeneca queue. Keep the archived SB calibration split.
  Partition the SB test scaffolds by digest("release-batch-v1", scaffold)
  modulo three. Evaluate the ChEMBL test set as one batch. No pooling of
  results as if separate batches were separate laboratories.
* For each batch of n pairs shortlist floor(0.6 n) by similarity and
  allocate B=floor(0.1 n) measurements. Break ties by parent then child ID.
  R is shortlist size minus B. A large error exceeds one log unit.
  Primary ceiling q=20%, sensitivity q=10% and 30%. For each q compare
  C=floor(fR), f in {0.50,0.75,1}, and m=floor(aB),
  a in {0.25,0.50,0.75,1}. Full-pool, half-core and half-core plus
  expansion with half the assays randomized reproduce the earlier
  comparisons. Also compare every fixed allocation including all-audit.
* Before audit, forecast yield from the destination's disjoint calibration
  shortlist. Use the lowest-risk fraction (C+m)/(R+B) of it, rounded down
  with at least one observation. Discount its count N to N²/sum_g N_g²
  over scaffolds and add 1/2 to each effective cell count. Average the
  certified release size over this beta-binomial forecast for m audits.
  Maximize this forecast, breaking ties by fewer audits, then smaller core.
  The forecast is a heuristic. It has no role in the finite-population
  guarantee. Commit all decisions and ranks before evaluating the outcomes.
  Evaluate expected release size, expected correct and compliant copies,
  joint violation probability and coverage exactly over random audits.
  Report deferred batches as zero and compare with the matching core alone.
* The separate downstream comparison holds the original ExpansionRx
  score, half-core and half-audit rule fixed. It isolates the contribution
  of extra copies at an identical measurement queue. Five scaffold folds,
  three audit draws and three paired training seeds per property, 30 epochs
  of Chemprop. Compare measured only, certified core, expanded core and all
  remaining shortlisted pairs. Report pooled out-of-fold MAE and paired
  scaffold bootstrap intervals conditional on the fitted models and draws.
  Fold draws and seeds are repeated evaluations, not independent molecules.
