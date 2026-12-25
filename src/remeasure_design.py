"""Reconstruct exclusive AID 1996 screening decisions and draw a blinded follow-up."""
import argparse
import csv
import hashlib
import json
import io
import math
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DEST = OUT / "disagreement_followup"
DENOM = 7708
SEED = 20261210
ARMS = ("history_only", "similarity_only")
PROTOCOL = ROOT / "protocol/disagreement_draw.md"
LOCKS = {
    PROTOCOL: "f966e27e5d1ca56b381136f1a4fa155e9876507706c3010a5498dfada6783881",
    OUT/"source_ranking/censored_selection.csv": "e57e9ef778b9ca96a26757040ef6b17a905f4339d57f2f6c699152736fa38b10",
    OUT/"source_extension/endpoints.csv": "359bfc6ac81116f071e19d3b9690f393dd39fb5cc32f34681c904e4e2448bdb7",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def store_new(directory, name, content):
    path = directory/name
    encoded = content.encode("utf-8")
    try:
        with path.open("xb") as handle:
            handle.write(encoded)
    except FileExistsError:
        if path.read_bytes() != encoded:
            raise FileExistsError(f"Existing file differs; use a fresh output directory: {path}")


def write(directory, name, rows):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    store_new(directory, name, handle.getvalue())


def pair(row):
    return row["parent"], row["child"]


def code(prefix, value):
    return prefix + hashlib.sha256((prefix + value).encode()).hexdigest()[:16]


def status(a, b):
    # Compare positive values on the mass/MW scale without first rounding their logs.
    left = Decimal(a["value_ug_ml"]) * Decimal(b["mw_g_mol"])
    right = Decimal(b["value_ug_ml"]) * Decimal(a["mw_g_mol"])
    lq, rq = a["qualifier"], b["qualifier"]
    if right < left:
        left, right, lq, rq = right, left, rq, lq
    if lq == rq == "=":
        return "error" if right > 10 * left else "within"
    if lq in ("<", "=") and rq in (">", "=") and right >= 10 * left:
        return "error"
    return "unresolved"


def selector_ranks(masks):
    """Recover ranks at original precision with the frozen transform-history fit."""
    from ranking import transform
    from source_ranking import budget_sample

    train = [r for r in read(OUT/"pairs.csv") if r["split"] == "dev"]
    train = budget_sample(train, 2279, "solubility-fitting-pair-v1|",
                          lambda r: "|".join(sorted(pair(r))))
    flags = defaultdict(list)
    for r in train:
        flags[transform(r)].append(int(r["error_gt_1"]))
    prior = sum(map(sum, flags.values())) / len(train)
    edits = {pair(r): transform(r) for r in read(OUT/"source_extension/accepted_edits.csv")}
    sim = {pair(r): float(r["similarity"]) for r in read(OUT/"source_extension/interval_pairs.csv")}
    scores = {}
    for key in masks:
        group = flags[edits[key]]
        scores[key] = (sum(group) + 5*prior)/(len(group) + 5)
    ranks = {}
    for method in ("transform_history", "similarity"):
        ordered = sorted(masks, key=lambda k: (scores[k] if method == "transform_history" else -sim[k],
                                              -sim[k], *k))
        ranks[method] = {key: i for i, key in enumerate(ordered, 1)}
        assert all((ranks[method][key] <= DENOM) == bool(int(row[method]))
                   for key, row in masks.items())
    return ranks


def prepare():
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.warning")
    base = ROOT/"data/raw/pubchem1996"
    locked = dict(LOCKS)
    locked.update({base/name: check for name, check in json.loads((base/"manifest.json").read_text())["sha256"].items()})
    for path, expected in locked.items():
        if digest(path) != expected:
            raise ValueError(f"Archive mismatch: {path}")
    raw = {r["PUBCHEM_SID"]: r for r in read(base/"AID1996.csv") if r["PUBCHEM_RESULT_TAG"].isdigit()}
    ends = {r["identity"]: r for r in read(OUT/"source_extension/endpoints.csv")}
    masks = {pair(r): r for r in read(OUT/"source_ranking/censored_selection.csv")}
    assert len(masks) == 15415
    ranks = selector_ranks(masks)

    @lru_cache(None)
    def material(key):
        e = ends[key]
        record = raw[e["sid"]]
        assert e["cid"] == record["PUBCHEM_CID"]
        assert Decimal(e["value_ug_ml"]) == Decimal(record["Solubility at pH 7.4_Mean"])
        assert e["qualifier"] == (record["Solubility at pH 7.4_Qualifier_Mean"] or "=")
        mol = Chem.MolFromSmiles(e["smiles"])
        key_full = Chem.MolToInchiKey(mol)
        assert key_full.split("-")[0] == key
        dep_mol = Chem.MolFromSmiles(record["PUBCHEM_EXT_DATASOURCE_SMILES"])
        if Chem.MolToSmiles(dep_mol) != Chem.MolToSmiles(mol):
            raise ValueError(f"Deposited and archived structures differ for SID {e['sid']}")
        return dict(compound_code=code("C", key_full), sid=e["sid"], cid=e["cid"],
                    full_inchikey=key_full, isomeric_smiles=e["smiles"],
                    deposited_smiles=record["PUBCHEM_EXT_DATASOURCE_SMILES"])

    groups = defaultdict(list)
    counts = defaultdict(Counter)
    for (a, b), r in sorted(masks.items()):
        h, s = int(r["transform_history"]), int(r["similarity"])
        arm = {(0, 0): "neither", (1, 1): "both", (1, 0): ARMS[0], (0, 1): ARMS[1]}[h, s]
        outcome = status(ends[a], ends[b])
        counts[arm][outcome] += 1
        if arm not in ARMS:
            continue
        row = dict(arm=arm, pair_id=code("P", a+"|"+b), parent=a, child=b,
                   status_strict=outcome, status_closed=r["outcome"],
                   rank_history=ranks["transform_history"][a, b],
                   rank_similarity=ranks["similarity"][a, b],
                   draw_rank="", selected=0, inclusion_probability=0)
        for k, key in (("parent", a), ("child", b)):
            row.update({f"{k}_{col}": v for col, v in material(key).items()})
            row[k+"_qualifier"] = ends[key]["qualifier"]
        groups[arm].append(row)
    return counts, groups, {str(k.relative_to(ROOT)): v for k, v in locked.items()}


def draw(groups, directory):
    import numpy as np

    for index, arm in enumerate(ARMS):
        pool = [r for r in groups[arm] if r["status_strict"] == "unresolved"]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, index])))
        for i, loc in enumerate(rng.permutation(len(pool)), 1):
            pool[loc].update(draw_rank=i, selected=int(i <= 100), inclusion_probability=100/len(pool))
    frame = groups[ARMS[0]] + groups[ARMS[1]]
    assert len({r["pair_id"] for r in frame}) == len(frame)
    write(directory, "frame.csv", frame)
    sample = sorted([r for r in frame if r["selected"]], key=lambda r: r["pair_id"])
    assert Counter(r["arm"] for r in sample) == {a: 100 for a in ARMS}
    write(directory, "sample.csv", sample)
    compounds = {}
    for r in sample:
        for k in ("parent", "child"):
            item = {v: r[k+"_"+v] for v in ("compound_code","sid","cid","full_inchikey","isomeric_smiles","deposited_smiles")}
            assert compounds.setdefault(item["compound_code"], item) == item
    write(directory, "blind_compounds.csv", sorted(compounds.values(), key=lambda r:r["compound_code"]))
    write(directory, "adjudication_template.csv",
          [dict(pair_id=r["pair_id"], outcome="", evidence="") for r in sample])
    return sample, len(compounds)


def count_interval(N, n, confirmed, missing, *, tail_denominator=80):
    """Invert each tail at 1/tail_denominator (default 1/80 for four tails)."""
    def upper_tail_accepts(K, x):
        lo, hi = max(0, n-(N-K)), min(n, K)
        lo = max(lo, x)
        mass_num = sum(math.comb(K, j)*math.comb(N-K, n-j) for j in range(lo, hi+1))
        return tail_denominator*mass_num >= math.comb(N, n)

    def first_satisfied(predicate):
        lo, hi = 0, N
        while lo < hi:
            middle = (lo+hi)//2
            if predicate(middle):
                hi = middle
            else:
                lo = middle+1
        return lo

    low = first_satisfied(lambda K: upper_tail_accepts(K, confirmed))
    # Reflect successes into failures to share the same monotone inversion.
    high = N - first_satisfied(lambda failures: upper_tail_accepts(failures, n-confirmed-missing))
    return low, high


def read_adjudications(path, sample):
    valid_ids = {r["pair_id"] for r in sample}
    results = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, strict=True)
        columns = reader.fieldnames or []
        if len(columns) != 3 or set(columns) != {"pair_id", "outcome", "evidence"}:
            raise ValueError("Adjudication CSV requires pair_id, outcome and evidence once each")
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"Malformed adjudication CSV row {line}")
            key, outcome, source = row["pair_id"].strip(), row["outcome"].strip(), row["evidence"].strip()
            if key not in valid_ids:
                raise ValueError(f"Unknown sampled pair on row {line}: {key}")
            if key in results or outcome not in ("", "error", "within", "unresolved"):
                raise ValueError(f"Invalid or duplicated sample outcome for {key}")
            if outcome in ("error", "within") and not source:
                raise ValueError(f"Adjudication requires evidence for {key}")
            results[key] = outcome
    return results


def analyze_sample(counts, sample, evidence):
    results = read_adjudications(evidence, sample) if evidence else {}
    summary = []
    for arm in ARMS:
        drawn = [r for r in sample if r["arm"] == arm]
        observed = Counter(results.get(r["pair_id"], "") for r in drawn)
        n = len(drawn)
        N = counts[arm]["unresolved"]
        errors, within = observed["error"], observed["within"]
        missing = n - errors - within
        lower, upper = count_interval(N, n, errors, missing)
        summary.append(dict(arm=arm, population_unresolved=N, sampled=n, confirmed_error=errors,
                            confirmed_within=within, missing=missing, lower_errors=lower, upper_errors=upper,
                            observed_unresolved_ht_total=None if missing else N*errors/n))
    h, s = summary
    kdiff = counts[ARMS[0]]["error"] - counts[ARMS[1]]["error"]
    stat = dict(
        ht_difference=None if h["missing"] or s["missing"] else
        (kdiff+h["observed_unresolved_ht_total"]-s["observed_unresolved_ht_total"])/DENOM,
        randomization_interval_95_lower=(kdiff+h["lower_errors"]-s["upper_errors"])/DENOM,
        randomization_interval_95_upper=(kdiff+h["upper_errors"]-s["lower_errors"])/DENOM,
        deterministic_outer_lower=(kdiff+h["confirmed_error"]-s["population_unresolved"]+s["confirmed_within"])/DENOM,
        deterministic_outer_upper=(kdiff+h["population_unresolved"]-h["confirmed_within"]-s["confirmed_error"])/DENOM,
        seed=SEED, kept=DENOM, known_error_count_difference=kdiff)
    return summary, stat


def planning(counts):
    populations = [counts[a]["unresolved"] for a in ARMS]
    plans = []
    for n in range(1, min(populations)+1):
        # Maximal variance for binary finite-population sampling (including FPC).
        var = sum(N**2 * (1-n/N) * math.floor(N/2)*math.ceil(N/2)/(N*(N-1)) / n for N in populations)
        plans.append((n, 1.96*math.sqrt(var)/DENOM))
    return plans


def main():
    import numpy as np

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--adjudications", type=Path, help="Optional CSV following adjudication_template.csv")
    cli.add_argument("--output-dir", type=Path,
                     help="Output directory. With evidence, defaults to a separate directory keyed by the input digest.")
    args = cli.parse_args()
    evidence_digest = digest(args.adjudications) if args.adjudications is not None else None
    directory = args.output_dir or (DEST/"returns"/evidence_digest if evidence_digest else DEST)
    directory.mkdir(parents=True, exist_ok=True)
    if args.adjudications is not None and directory.resolve() == DEST.resolve():
        cli.error("Use a separate output directory for adjudicated results")
    if evidence_digest:
        reserved = ("frame.csv", "sample.csv", "blind_compounds.csv", "adjudication_template.csv",
                    "counts.csv", "sample_resolution.csv", "planning.csv", "summary.json", "design_sha256.txt")
        if any(p.exists() and p.samefile(args.adjudications) for p in (directory/f for f in reserved)):
            cli.error("The adjudication CSV overlaps an output file. Use another output directory.")
    counts, groups, locks = prepare()
    sample, n_compounds = draw(groups, directory)
    fields = ["error", "within", "unresolved"]
    write(directory, "counts.csv", [dict(arm=arm, **{k: v[k] for k in fields}, pairs=sum(v.values())) for arm, v in sorted(counts.items())])
    summary, results = analyze_sample(counts, sample, args.adjudications)
    write(directory, "sample_resolution.csv", summary)
    plans = planning(counts)
    example = [r for r in plans if r[0] in (50, 100, 200, 300, 400, 500)]
    write(directory, "planning.csv", [dict(n_per_arm=n, worst_case_normal_95_half_width=w) for n,w in example])
    results.update(blind_compounds=n_compounds, locked_hashes=locks,
                   rng=f"NumPy {np.__version__} PCG64",
                   sampled_pairs=200, n_per_arm_for_previous_point_effect=next(n for n,w in plans if w <= 51/3836),
                   previous_point_effect_abs=51/3836,
                   worst_case_planning_half_width_n100=dict(plans)[100],
                   unique_unresolved_endpoints=len({r[k] for g in groups.values() for r in g if r["status_strict"]=="unresolved" for k in ("parent","child")}),
                   evidence_path=str(args.adjudications) if args.adjudications else None)
    if args.adjudications:
        results["evidence_sha256"] = evidence_digest
    store_new(directory, "summary.json", json.dumps(results, indent=2)+"\n")
    names = ["frame.csv","sample.csv","blind_compounds.csv","adjudication_template.csv","counts.csv","sample_resolution.csv","planning.csv","summary.json"]
    store_new(directory, "design_sha256.txt", "".join(f"{digest(directory/n)}  {n}\n" for n in names))
    print(json.dumps({k:v for k,v in results.items() if k != "locked_hashes"},indent=2))


if __name__ == "__main__":
    main()
