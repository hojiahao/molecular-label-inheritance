# Retaining whole-pool decisions with a ranked fallback

This rule was designed after inspecting the transfer results. The 48 cells
are retrospective replays on eight previously examined panels. No audit is
used to select the risk score, ceiling, fraction or subset. No additional
assays or model fits enter this analysis.

Use the original 60% shortlist and 10% budget. Randomize all slots for the
main comparison and half for sensitivity. Spend the other slots on the
highest scores. Fix the lowest-risk half (round down) of the remaining
population before the simple random sample. Compare the original whole-pool
test, two tests with 2.5% each, and the nested rule with 5% total risk.
The main ceiling is 20% and sensitivity ceilings are 10% and 30%.

For n pairs, m audits and error ceiling q, let k=floor(q(n-m)).
For K errors in the population let F_K be the hypergeometric CDF of the
observed count X. Release all n-m if X<=h, with h the greatest x for which
F_(k+1+x)(x)<0.05. Use h=-1 if none pass. The test keeps equality in the
confidence set, matching the original inversion. Adding one error to
the population increases X by at most one under a common sample.

The probability of a whole-pool release above q is maximal at K=k+1+h.
Below that point the event is at least k+1 errors outside the sample,
which becomes more probable as K grows. Above it the event is X<=h,
which becomes less probable. Write beta for this maximum, or zero if h=-1.
If whole release fails, test only the pre-ranked half using 0.05-beta and
the same procedure on its own sampled and unsampled counts. Return no
copies for an empty remainder. The bound holds because conditional on the
number sampled inside this half, its sample is uniform. Apply it to a
hypothetical subset test on every draw, before restricting to failed
whole-pool tests. A union bound gives 0.05. Conditioning on a failed first
test directly would invalidate the uniform-sampling argument.

For each design, the released count weakly dominates whole release for each
draw. The guarantee bounds the probability of release AND excess error,
not the error probability conditional on a release or the probability of
at least one breach over all designs. An equal split or targeted core can
produce higher expected yield by sacrificing whole-pool opportunities.

The scorer multiplies exact sample counts in the two strata, including
draws with no release. It verifies total mass, both error bounds and the
archived full-release expectation before writing outputs/independent_release/nested.csv.
The model training experiment uses the earlier targeted core and expansion.
