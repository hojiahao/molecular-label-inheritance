"""Assess label copying using sealed structural pairs and a property-specific tolerance."""
import hashlib
import itertools
import json
import platform
from collections import Counter, defaultdict
from decimal import Decimal

import numpy as np
import rdkit

from audit import OUT, RAW, ROOT
from external_risk_coverage import DRAWS, PERCENT, SEED, endpoint_components
from logd_identity import PRIOR_NAMES
from logd_records import DEST
from ranking import transform
from source_ranking import budget_sample, dev_scaffold, read, write
from uncertainty import ordering

TOLERANCES = tuple(map(Decimal, ("0.5", "1.0", "1.5")))


def endpoints(rows):
    return {r[k] for r in rows for k in ("parent", "child")}


def difference(row, data):
    return abs(data[row["parent"]]-data[row["child"]])


def history(training):
    freq = defaultdict(list)
    for r in training:
        freq[transform(r)].append(int(r["error_gt_1"]))
    prior = sum(map(sum, freq.values())) / len(training)
    return prior, freq


def assign_scores(rows, histories):
    for r in rows:
        assert "parent_logd" not in r and "abs_delta" not in r
        r["rank_similarity"] = -float(r["similarity"])
        for name, (prior, freq) in histories.items():
            obs = freq.get(transform(r), ())
            r["support_"+name] = len(obs)
            r["rank_"+name] = (sum(obs)+5*prior)/(len(obs)+5)


def draws(group_labels, orders, errors):
    labels, groups = np.unique(group_labels, return_inverse=True)
    n = len(labels)
    if n < 5:
        return None
    probs = np.full(n, 1/n)
    rng = np.random.default_rng(SEED)
    samples = np.empty((DRAWS, len(orders), len(PERCENT), len(TOLERANCES)))
    for d in range(DRAWS):
        weights = rng.multinomial(n, probs)[groups]
        kept = (weights.sum()*PERCENT+99)//100
        for i, order in enumerate(orders):
            w = weights[order]
            cumulative = np.cumsum(w)
            cut = np.searchsorted(cumulative, kept)
            flags = errors[order]
            sums = np.cumsum(w[:, None]*flags, axis=0)
            samples[d, i] = (sums[cut]-(cumulative[cut]-kept)[:, None]*flags[cut])/kept[:, None]
    assert np.all(samples[:, :, -1] == samples[:, :1, -1])
    return samples


def interval(target, values, unit):
    target[unit+"_025"], target[unit +
                                "_975"] = (("", "") if values is None else np.quantile(values, [.025, .975]))


def main():
    structural = read(DEST / "structural_pairs.csv")
    assert len(structural) == len({(r["parent"], r["child"]) for r in structural})
    data = {r["identity"]: Decimal(r["logd"]) for r in read(DEST/"endpoints.csv")}
    aq = [r for r in read(OUT/"pairs.csv") if r["split"] == "dev"]
    assert len(aq) == 2279 and endpoints(aq).isdisjoint(endpoints(structural))
    aq_history = history(aq)
    train = [r for r in structural if dev_scaffold(r["scaffold"])]
    accepted = [r for r in structural if int(r["accepted_070"])]
    strict = [r for r in accepted if int(r["fully_disjoint"])]
    held = [r for r in accepted if not dev_scaffold(r["scaffold"])]
    assert endpoints(train).isdisjoint(endpoints(held))
    assert {r["scaffold"] for r in train}.isdisjoint(r["scaffold"] for r in held)
    trained = budget_sample(train, 2279, "solubility-fitting-pair-v1|",
                            lambda r: "|".join(sorted((r["parent"], r["child"]))))
    labeled_train = [dict(r, error_gt_1=difference(r, data) > 1) for r in trained]
    settings = [("primary", accepted, {"solubility_history": aq_history}),
                ("fully_disjoint", strict, {"solubility_history": aq_history})]
    if min(len({r["scaffold"] for r in group}) for group in (train, held)) >= 5:
        settings.append(("logd_scaffold_holdout", held, {"solubility_history": aq_history,
                                                         "logd_history": history(labeled_train)}))
    summaries, differences, diagnostic, cases, greedy = [], [], [], [], []
    for setting, subset, histories in settings:
        rows = [dict(r) for r in subset]
        if not rows:
            diagnostic.append(dict(population=setting, accepted=0))
            continue
        assign_scores(rows, histories)
        methods = ["similarity", *histories]
        orders = [np.array(ordering(rows, m)) for m in methods]
        # Test labels are joined only after every rank and tie break is determined.
        for r in rows:
            r.update(population=setting, parent_logd=data[r["parent"]], child_logd=data[r["child"]],
                     abs_delta=difference(r, data))
        errors = np.array([[int(r["abs_delta"] > t) for t in TOLERANCES] for r in rows])
        components = endpoint_components(rows)
        scaffolds = [r["scaffold"] for r in rows]
        groups = {"component": components, "scaffold": scaffolds}
        boot = {unit: draws(g, orders, errors) for unit, g in groups.items()}
        screened_ids = endpoints(rows)
        info = dict(population=setting, accepted=len(rows), molecules=len(screened_ids),
                    components=len(set(components)), scaffolds=len(set(scaffolds)),
                    largest_component_pairs=max(Counter(components).values()),
                    largest_scaffold_pairs=max(Counter(scaffolds).values()),
                    unseen_solubility_edits=sum(not r["support_solubility_history"] for r in rows),
                    unseen_logd_edits=(sum(not r["support_logd_history"] for r in rows) if "logd_history" in histories else ""))
        diagnostic.append(info)
        used = set()
        for idx in orders[0]:
            r = rows[idx]
            if used.isdisjoint((r["parent"], r["child"])):
                used.update((r["parent"], r["child"]))
                greedy.append(
                    dict(population=setting, parent=r["parent"], child=r["child"], abs_delta=r["abs_delta"]))
        for i, (method, order) in enumerate(zip(methods, orders)):
            for j, pc in enumerate(PERCENT):
                k = int((pc*len(rows)+99)//100)
                sub = order[:k]
                for l, tol in enumerate(TOLERANCES):
                    n = int(sum(errors[sub, l]))
                    line = dict(population=setting, method=method, target_percent=int(pc),
                                realized_coverage=k/len(rows), tolerance=tol, screened=len(rows), kept=k,
                                errors=n, risk=n/k)
                    for unit, sample in boot.items():
                        interval(line, None if sample is None else sample[:, i, j, l], unit)
                    summaries.append(line)
            for rank, idx in enumerate(order, 1):
                rows[idx]["position_"+method] = rank
        for a, b in itertools.combinations(range(len(methods)), 2):
            for j, pc in enumerate(PERCENT):
                k = int((pc*len(rows)+99)//100)
                delta = int(sum(errors[orders[b][:k], 1])) - int(sum(errors[orders[a][:k], 1]))
                line = dict(population=setting, reference=methods[a], comparator=methods[b], target_percent=int(pc),
                            kept=k, difference=delta/k)
                for unit, sample in boot.items():
                    interval(line, None if sample is None else sample[:, b, j, 1]-sample[:, a, j, 1], unit)
                differences.append(line)
        for r, c in zip(rows, components):
            r.update(component=c, error_gt_1=int(r["abs_delta"] > 1))
            cases.append(r)

    def save(name, rows):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        write(DEST/name, [{k: r.get(k, "") for k in keys} for r in rows])
    for filename, rows in [("risk.csv", summaries), ("paired_differences.csv", differences),
                           ("populations.csv", diagnostic), ("ranked_cases.csv", cases), ("greedy_pairs.csv", greedy)]:
        save(filename, rows)
    paths = [RAW/name for name in PRIOR_NAMES] + [OUT/"pairs.csv"] + list((RAW/"logd").glob("*")) + [
        ROOT/"protocol/logd.md", ROOT/"protocol/logd_numeric.md"]
    paths += [ROOT/"src"/(name+".py") for name in ["chemistry", "audit", "source_ranking", "uncertainty", "ranking",
                                                   "external_risk_coverage", "pubchem1996_records", "fetch_chembl", "fetch_logd", "logd_identity", "logd_records", "logd_analysis"]]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    assert hashes["protocol/logd.md"] == "d77859805cd18193eef26877dc6e8b6cba624745f150ab227b8effc779fdcf32"
    assert hashes["protocol/logd_numeric.md"] == "cae47e15f898fc07c97586434647696f488473b49c851d2e7bf50905b9aea341"
    split = dict(training_candidates=len(train), training_ids=len(endpoints(train)), training_pairs_used=len(trained),
                 training_scaffolds=len({r["scaffold"] for r in train}), evaluation_pairs=len(held),
                 evaluation_ids=len(endpoints(held)), evaluation_scaffolds=len({r["scaffold"] for r in held}),
                 common_scaffolds=0, common_identities=0)
    meta = dict(python=platform.python_version(), rdkit=rdkit.__version__, numpy=np.__version__, draws=DRAWS, seed=SEED,
                input_sha256=hashes, scope="assay-specific observed differences", logd_split=split,
                literal_equals_cohort=dict(records=0, candidates=0, accepted=0, risk=None))
    (DEST/"run.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(json.dumps(diagnostic, indent=2))


if __name__ == "__main__":
    main()
