"""Evaluate matched independent prefixes. See README.md."""

import csv, argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from score import read, paired


def run(ref, pred, out, arms, seeds, reps):
    R = {}
    P = {}
    counters = defaultdict(int)
    counts = defaultdict(lambda: np.zeros(6, dtype=int))
    for r in read(ref):
        key = (r["dataset"], r["qid"], r["pid"])
        if (
            key in R
            or r["depth"] < 0
            or r["action"] not in ("end", "go", "mixed", "unknown")
            or r["forced"] not in ("none", "dead", "limit")
        ):
            raise ValueError(key)
        R[key] = r
        counters[(key[0], r["action"], r["forced"])] += 1
    if not R:
        raise ValueError("no reference")
    required = {
        k
        for k, r in R.items()
        if r["forced"] == "none" and r["action"] in ("end", "go")
    }
    for z in read(pred):
        key = (z["dataset"], z["qid"], z["pid"])
        a = z["arm"]
        s = int(z["seed"])
        if (
            key not in R
            or a not in arms
            or s not in seeds
            or (key, a, s) in P
            or not 0 <= z["delta"] <= 1
        ):
            raise ValueError((key, a, s))
        P[key, a, s] = z
    scores = defaultdict(lambda: defaultdict(list))
    clusters = {}
    for key in sorted(required):
        d, q, pid = key
        r = R[key]
        stop = r["action"] == "end"
        if clusters.setdefault((d, q), r.get("cluster", q)) != r.get("cluster", q):
            raise ValueError("inconsistent cluster")
        for a in arms:
            for s in seeds:
                if (key, a, s) not in P:
                    raise ValueError(("missing", key, a, s))
                z = P[key, a, s]
                end = z["delta"] >= 0.5
                for h in [
                    "all",
                    "root" if not r["depth"] else "later",
                    "stratum_" + r["stratum"],
                ]:
                    c = counts[d, h, a, s]
                    c[:4] += np.array(
                        [
                            stop and end,
                            not stop and end,
                            stop and not end,
                            not stop and not end,
                        ],
                        dtype=int,
                    )
                    metric = "late" if stop else "early"
                    scores[d, h, metric][q, a, s].append(int(end != stop))
                    if not stop and r["relations"]:
                        hit = int(z["top_relation"] in r["relations"])
                        scores[d, h, "relation_hit"][q, a, s].append(hit)
                        c[4] += hit
                        c[5] += 1
    out.mkdir(exist_ok=True, parents=True)
    with open(out / "reference_counts.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "action", "forced", "n"])
        w.writerows([*k, n] for k, n in sorted(counters.items()))
    with open(out / "pooled.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "dataset",
                "group",
                "arm",
                "seed",
                "TP_end",
                "FP_end",
                "FN_end",
                "TN_end",
                "relation_hits",
                "n_relation",
                "end_precision",
                "end_recall",
            ]
        )
        for k, v in sorted(counts.items()):
            tp, fp, fn = v[:3]
            w.writerow(
                [
                    *k,
                    *v,
                    tp / (tp + fp) if tp + fp else "",
                    tp / (tp + fn) if tp + fn else "",
                ]
            )
    with open(out / "prefix_scores.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "dataset",
                "group",
                "metric",
                "n_questions",
                "n_prefix",
                "arm",
                "seed",
                "mean",
                "low95",
                "high95",
            ]
        )
        for (d, h, m), tab in sorted(scores.items()):
            qs = sorted({q for q, a, s in tab})
            head = [d, h, m, len(qs), sum(len(tab[q, arms[0], seeds[0]]) for q in qs)]
            M = {}
            for a in arms:
                arr = np.array([[np.mean(tab[q, a, s]) for q in qs] for s in seeds])
                for s, x in zip(seeds, arr):
                    w.writerow([*head, a, s, x.mean(), "", ""])
                M[a] = arr.mean(0)
                w.writerow([*head, a, "mean", M[a].mean(), "", ""])
            for a, b in [
                ("D", "S"),
                ("D", "U"),
                ("D", "P"),
                ("D", "R"),
                ("D", "T"),
                ("T", "R"),
            ]:
                if a in M and b in M:
                    delta = M[a] - M[b]
                    ci = paired(delta[:, None], [clusters[d, q] for q in qs], reps)
                    w.writerow(
                        [*head, a + "-" + b, "paired", delta.mean(), ci[0, 0], ci[1, 0]]
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ["ref", "pred", "out"]:
        p.add_argument(a, type=Path)
    p.add_argument("--arms", nargs="+", default=["D", "S", "U"])
    p.add_argument("--seeds", nargs="+", type=int, default=[13, 37, 73])
    p.add_argument("--reps", type=int, default=10000)
    run(**vars(p.parse_args()))
