"""Plan one partial-release audit before measuring any labels in the new batch.

The history contains scaffold-disjoint, out-of-fold shortlists in order of
increasing risk. Each row is (scaffold, binary copy error). Historical ranks
predict yield only. The actual release decision still uses the exact
hypergeometric upper count on an independently sampled audit.
"""
from collections import Counter
from math import exp, fsum, lgamma, sqrt

from finite_batch_audit import remaining_upper
from partial_release import release_size


def _prefix_estimate(folds, pool, shortlist):
    """Match the audit pool's rank fraction separately within each fold."""
    counts = Counter()
    errors = 0
    for fold in folds:
        prefix = max(1, len(fold) * pool // shortlist)
        for scaffold, error in fold[:prefix]:
            counts[scaffold] += 1
            errors += int(error)

    # Discount related pairs as though errors within a scaffold were identical.
    # This is a planning heuristic for uncertainty, not a coverage guarantee.
    n = sum(counts.values())
    effective = n * n / sum(count * count for count in counts.values())
    alpha = 0.5 + effective * errors / n
    beta = 0.5 + effective * (n - errors) / n
    return n, errors, effective, alpha, beta


def _forecast(core, fringe, audits, ceiling_pct, alpha, beta):
    """Integrate release size over the beta-binomial predictive audit count."""
    # Log weights omit terms independent of x. Normalize over all counts,
    # including those that produce no release.
    weights = [
        lgamma(alpha + x) - lgamma(x + 1)
        + lgamma(beta + audits - x) - lgamma(audits - x + 1)
        for x in range(audits + 1)
    ]
    peak = max(weights)
    weights = [exp(w - peak) for w in weights]
    issued = []
    for x, weight in enumerate(weights):
        upper = remaining_upper(core + audits, audits, x)
        size = release_size(core, fringe, upper, ceiling_pct)
        # Flipping one population label changes any sample count by at most
        # one, so the inverted total upper count grows by at least one when
        # x increases by one. The remaining upper count cannot decrease.
        if size == 0:
            break
        issued.append(weight * size)
    return fsum(issued) / fsum(weights)


def candidate_designs(history, copies, budget, ceiling_pct=20):
    """Return forecasts for all 12 predeclared core and audit allocations.

    Each fold of history is already shortlisted and scored out of fold.
    copies + budget equals the size of the new shortlist. No target labels,
    audit observations or target risk scores enter the planner.
    """
    if copies < 2 or budget < 1 or not 0 <= ceiling_pct < 100:
        raise ValueError("Invalid copy count, measurement budget or ceiling")
    folds = [list(fold) for fold in history]
    if not folds or not all(folds):
        raise ValueError("Each calibration fold needs a nonempty shortlist")
    seen = set()
    for fold in folds:
        groups = set()
        for scaffold, error in fold:
            if scaffold is None or error not in (0, 1):
                raise ValueError("Expected a scaffold and a binary copy error")
            groups.add(scaffold)
        if not seen.isdisjoint(groups):
            raise ValueError("Calibration folds share a scaffold")
        seen.update(groups)

    designs = []
    for audit_pct in (25, 50, 75, 100):
        audits = budget * audit_pct // 100
        for core_pct in (50, 75, 100):
            core = copies * core_pct // 100
            n, errors, effective, alpha, beta = _prefix_estimate(
                folds, core + audits, copies + budget
            )
            risk = alpha / (alpha + beta)
            forecast = _forecast(core, copies - core, audits, ceiling_pct, alpha, beta)
            designs.append(dict(
                core_pct=core_pct, audit_pct=audit_pct, core=core, audits=audits,
                targeted=budget - audits, ceiling_pct=ceiling_pct,
                history_pairs=n, history_errors=errors, effective_pairs=effective,
                predicted_risk=risk,
                risk_sd=sqrt(risk * (1 - risk) / (alpha + beta + 1)),
                predicted_copies=forecast,
            ))
    return designs


def choose_design(history, copies, budget, ceiling_pct=20):
    """Maximize forecast yield. Ties favor fewer audits, then a smaller core."""
    designs = candidate_designs(history, copies, budget, ceiling_pct)
    return max(designs, key=lambda row: row["predicted_copies"])
