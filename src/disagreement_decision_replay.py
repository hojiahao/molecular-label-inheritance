"""Fixed-sample decision probabilities on the two masked, fully measured panels."""
from collections import Counter
from fractions import Fraction
from math import comb

from disagreement_cap import save
from disagreement_decision import decision
from disagreement_masked_control import OUT, masked_panels
from remeasure_design import count_interval


def sampling_outcomes(population, total_errors, sample):
    """Return exact arm-wise interval and number of samples producing each count."""
    smallest_count = max(0, sample + total_errors - population)
    largest_count = min(sample, total_errors)
    outcomes = []
    for observed in range(smallest_count, largest_count + 1):
        lower, upper = count_interval(population, sample, observed, 0)
        multiplicity = comb(total_errors, observed) * comb(population - total_errors, sample - observed)
        outcomes.append((observed, lower, upper, multiplicity))
    assert sum(row[-1] for row in outcomes) == comb(population, sample)
    return outcomes


def replay(known_difference, history, similarity, budget):
    nh, eh = history
    ns, es = similarity
    h, s = min(nh, budget), min(ns, budget)
    h_outcomes = sampling_outcomes(nh, eh, h)
    s_outcomes = sampling_outcomes(ns, es, s)
    truth = known_difference + eh - es
    counts = Counter()
    for xh, lh, uh, wh in h_outcomes:
        for xs, ls, us, ws in s_outcomes:
            weight = wh * ws
            lo = known_difference + lh - us
            hi = known_difference + uh - ls
            counts[decision(lo, hi)] += weight
            if lo <= truth <= hi:
                counts["covers_truth"] += weight
            # This is the sign of the expansion estimate, before accounting for uncertainty.
            estimated_numerator = known_difference*h*s + nh*xh*s - ns*xs*h
            if estimated_numerator * truth > 0:
                counts["point_sign_correct"] += weight

    total = comb(nh, h) * comb(ns, s)
    actions = ["use_history", "use_similarity", "retain_current_policy"]
    assert sum(counts[a] for a in actions) == total
    assert 100 * counts["covers_truth"] >= 95 * total
    return {key: Fraction(counts[key], total) for key in actions + ["covers_truth", "point_sign_correct"]}


def main():
    output = OUT / "disagreement_decision_replay"
    output.mkdir(exist_ok=True)
    summary = []
    for tail, _, _, _, kept, counts, known, truth in masked_panels():
        nh, ns = (counts[a, "unresolved"] for a in (1, -1))
        eh, es = (counts[a, "unresolved_errors"] for a in (1, -1))
        for budget in (100, 311):
            probs = replay(known, (nh, eh), (ns, es), budget)
            row = dict(lower_percentile=tail, upper_percentile=100-tail, retained_per_rule=kept,
                       known_history_errors=counts[1,"known_errors"],
                       known_similarity_errors=counts[-1,"known_errors"],
                       unresolved_history=nh, unresolved_similarity=ns,
                       masked_true_history_errors=eh, masked_true_similarity_errors=es,
                       true_history_minus_similarity=truth, budget_per_arm=budget,
                       sample_history=min(budget,nh), sample_similarity=min(budget,ns))
            row.update({f"p_{key}": f"{float(value):.12g}" for key, value in probs.items()})
            summary.append(row)
    save(output / "decision_probabilities.csv", summary)


if __name__ == "__main__":
    main()
