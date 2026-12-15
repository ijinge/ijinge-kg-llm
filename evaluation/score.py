"""Question-paired retrieval evaluation. Python >=3.10 and NumPy."""

import argparse, csv, json
from pathlib import Path
from collections import defaultdict
import numpy as np


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def check(a):
    if not isinstance(a, list) or any(
        not isinstance(x, str) or not x.strip() for x in a
    ):
        raise ValueError("entity IDs must be nonempty strings in an array")
    return set(a)


def metric(g, paths, k):
    if not g or not isinstance(paths, list):
        raise ValueError("gold must be nonempty and paths a list")
    pred = set()
    first = None
    for p in paths[:k]:
        z = check(p)
        if not z:
            raise ValueError("use [] for no completed paths; omit empty paths")
        if first is None:
            first = len(z & g) / len(z)
        pred.update(z)
    n = len(g & pred)
    return [2 * n / (len(g) + len(pred)), float(first or 0.0), n / len(g)]


def run(gold, preds, out, k, seeds, arms, reps):
    if (
        k < 1
        or reps < 1
        or len(set(arms)) != len(arms)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("invalid configuration")
    clusters = {}
    G = defaultdict(dict)
    P = defaultdict(dict)
    for row in read(gold):
        d, q = row["dataset"], row["qid"]
        if q in G[d] or not check(row["gold"]):
            raise ValueError(("invalid gold", d, q))
        G[d][q] = set(row["gold"])
        clusters[d, q] = row.get("cluster", q)
    if not G:
        raise ValueError("no questions")
    for r in read(preds):
        d, q, a, s = r["dataset"], r["qid"], r["arm"], int(r["seed"])
        if (
            d not in G
            or q not in G[d]
            or a not in arms
            or s not in seeds
            or q in P[d, a, s]
        ):
            raise ValueError(("unexpected prediction", d, q, a, s))
        P[d, a, s][q] = metric(G[d][q], r["paths"], k)
    out.mkdir(exist_ok=True, parents=True)
    with open(out / "scores.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "dataset",
                "K",
                "n",
                "arm_or_difference",
                "seed",
                "metric",
                "value",
                "low95",
                "high95",
            ]
        )
        for d in sorted(G):
            ids = sorted(G[d])
            N = len(ids)
            M = {}

            def report(a, s, m, ci=None):
                for j, name in enumerate(["F1", "FirstSetPrecision", "RecallK"]):
                    w.writerow(
                        [d, k, N, a, s, name, m[j]]
                        + (["", ""] if ci is None else list(ci[:, j]))
                    )

            for a in arms:
                mats = []
                for s in seeds:
                    z = P[d, a, s]
                    if z.keys() != G[d].keys():
                        raise ValueError(("missing rows", d, a, s, len(G[d]) - len(z)))
                    mat = np.array([z[q] for q in ids])
                    mats.append(mat)
                    report(a, s, mat.mean(0))
                M[a] = np.mean(mats, axis=0)
                report(a, "mean", M[a].mean(0))
            pairs = [
                "D-S",
                "D-U",
                "V-C",
                "V-A",
                "V-D",
                "E-A",
                "F-E",
                "V-F",
                "V-E",
                "U-V",
                "D-B",
                "D-C",
                "B-A",
                "C-A",
                "S-B",
                "D-A",
                "D-C-B+A",
                "D-R",
                "D-P",
                "D-T",
                "T-R",
            ]
            for pair in pairs:
                letters = pair[::2]
                if not all(x in M for x in letters):
                    continue
                delta = M[letters[0]].copy()
                for op, x in zip(pair[1::2], letters[1:]):
                    delta += M[x] * (1 if op == "+" else -1)
                report(
                    pair,
                    "paired",
                    delta.mean(0),
                    paired(delta, [clusters[d, q] for q in ids], reps),
                )


def paired(delta, groups, reps):
    rng = np.random.default_rng(20261214)
    _, idx = np.unique(groups, return_inverse=True)
    idx = idx.ravel()
    count = np.bincount(idx)
    n = len(count)
    sums = np.zeros((n, delta.shape[1]))
    np.add.at(sums, idx, delta)
    vals = []
    for i in range(0, reps, 64):
        b = rng.integers(0, n, (min(64, reps - i), n))
        vals.append(sums[b].sum(1) / count[b].sum(1)[:, None])
    return np.quantile(np.vstack(vals), [0.025, 0.975], axis=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ["gold", "preds", "out"]:
        p.add_argument(a, type=Path)
    p.add_argument("--k", required=True, type=int)
    p.add_argument("--seeds", nargs="+", default=[13, 37, 73], type=int)
    p.add_argument("--arms", nargs="+", default=list("ABCDSUV"))
    p.add_argument("--reps", type=int, default=10000)
    run(**vars(p.parse_args()))
