"""Construct globally consistent completions for a contrast of two fixed selectors."""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def read(path):
    with path.open() as stream:
        yield from csv.DictReader(stream)


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    folder = OUT / "source_ranking"
    screened = list(read(folder / "censored_selection.csv"))
    edges = defaultdict(list)
    used = {r[end] for r in screened for end in ("parent", "child")}
    for r in screened:
        direction = int(r["transform_history"]) - int(r["similarity"])
        if direction:
            a, b = r["parent"], r["child"]
            edges[a].append((b, direction))
            edges[b].append((a, direction))
    intervals = {r["identity"]: (float(r["log_bound"]), r["qualifier"])
                 for r in read(OUT / "source_extension" / "endpoints.csv") if r["identity"] in used}
    assert len(intervals) == len(used)
    # Every censored value stays within a factor of ten of the reported limit.
    # The states are mathematical examples, never estimates of the latent labels.
    offsets = (0.001, 0.25, 0.5, 0.75, 1.)
    options = {}
    for key, (bound, qualifier) in intervals.items():
        assert qualifier in ("=", ">", "<")
        direction = 1 if qualifier == ">" else -1
        options[key] = (bound,) if qualifier == "=" else tuple(bound + direction*x for x in offsets)
    movable = sorted(k for k in edges if len(options[k]) > 1)
    result, assignments = [], {}
    for sign, name in ((-1, "history_lower"), (1, "history_higher")):
        value = {k: possible[0] for k, possible in options.items()}
        # Each move must strictly improve an integer score, so this terminates.
        changed = True
        while changed:
            changed = False
            for key in movable:
                def score(candidate):
                    return sign * sum(w * (abs(candidate - value[other]) > 1)
                                      for other, w in edges[key])
                current = score(value[key])
                best = max(options[key], key=score)
                if score(best) > current:
                    value[key] = best
                    changed = True
        assignments[name] = value
        for k, (bound, qualifier) in intervals.items():
            assert {"=": value[k] == bound, ">": value[k] > bound, "<": value[k] < bound}[qualifier]
            assert abs(bound - value[k]) <= 1.00000001
        selected = {"similarity": 0, "transform_history": 0}
        kept = {m: 0 for m in selected}
        for r in screened:
            error = abs(value[r["parent"]] - value[r["child"]]) > 1
            assert r["outcome"] == "unresolved" or (r["outcome"] == "error") == error
            for m in selected:
                if int(r[m]):
                    selected[m] += int(error)
                    kept[m] += 1
        assert kept["similarity"] == kept["transform_history"]
        delta = selected["transform_history"] - selected["similarity"]
        assert sign * delta > 0
        result.append(dict(completion=name, kept=kept["similarity"],
                           similarity_errors=selected["similarity"],
                           history_errors=selected["transform_history"], difference_errors=delta,
                           risk_difference=delta/kept["similarity"]))
    witness_rows = [dict(identity=k, qualifier=intervals[k][1], reported_log_bound=intervals[k][0],
                         **{name: values[k] for name, values in assignments.items()})
                    for k in sorted(used) if intervals[k][1] != "="]
    write(folder / "censored_witnesses.csv", result)
    write(folder / "censored_witness_values.csv", witness_rows)


if __name__ == "__main__":
    main()
