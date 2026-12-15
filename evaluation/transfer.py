"""Paired, offline evaluation of executable training patterns with saved Qwen decisions."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

from kgqa.cases import compile_cases, decide, embeddings, query_key, retrieve, vote
from kgqa.data import read as questions
from kgqa.data import schema
from kgqa.denotation import f1
from kgqa.encoder import Encoder
from kgqa.graph import Graph
from kgqa.outcomes import write_result
from kgqa.progress import Progress, report

from .outcomes import cluster_key
from .score import paired, read
from .verify_outcomes import replay


def key(q):
    return cluster_key(q["id"], q.get("cluster", q["id"])), query_key(q)


def select_questions(base, cfg, split, meta):
    data = questions(cfg["name"], split, cfg["eval_limit"], meta)
    if cfg.get("sample"):
        wanted = set(json.loads((base / cfg["sample"]).read_text("utf8")))
        return (q for q in questions(cfg["name"], split, 0, meta) if q["id"] in wanted)
    return itertools.islice(data, cfg["offset"], None)


def proposals(base, cfg, split, device):
    name = cfg["name"]
    depth = cfg["depth"]
    bank = base / "transfer" / "train"
    limit = cfg.get("pattern_limit", cfg["limit"])
    compile_cases(name, limit, depth, bank, device)
    train = list(questions(name, "train", limit, True))
    cases = list(read(bank / "patterns.jsonl"))
    valid = [j for j, (_, paths) in enumerate(cases) if paths]
    keys = [key(train[j]) for j in valid]
    vectors = np.load(bank / "vectors.npy")[valid]
    queries = list(select_questions(base, cfg, split, True))
    if not queries or len({r["id"] for r in queries}) != len(queries):
        raise ValueError("Empty or duplicated evaluation IDs")
    enc = Encoder("e5", device)
    try:
        qvectors = embeddings(enc, queries)
    finally:
        enc.db.close()
    sc = schema(name)
    progress = Progress("execute on " + split, len(queries))
    stream = select_questions(base, cfg, split, False)
    for i, (meta, q) in enumerate(zip(queries, stream, strict=True)):
        if meta["id"] != q["id"]:
            raise ValueError("Mismatched question order")
        if i % 128 == 0:
            batch = qvectors[i : i + 128] @ vectors.T
        near = retrieve(batch[i % 128], keys, key(meta))
        neighbors = [(sim, *cases[valid[j]]) for j, sim in near]
        graph = Graph(q["graph"], sc)
        candidate = vote(graph, q["seeds"], neighbors)
        if candidate:
            replay(graph, q["seeds"], candidate)
        progress.update(i + 1)
        yield {"qid": q["id"], "proposal": candidate}


def answer(row):
    if row is None:
        return []
    return row["answers"]


def compare(r, choice, proposal, gold):
    ranked = r["ranked"]
    first = ranked[0] if ranked else None
    j = choice["selected"]
    if (
        r["qid"] != choice["qid"]
        or (ranked and (type(j) != int or not 0 <= j < len(ranked)))
        or (not ranked and j is not None)
    ):
        raise ValueError("Bad saved selection")
    original = ranked[j] if ranked else None
    selected = decide(proposal, lambda: original)
    active = proposal is not None and selected is proposal
    inside = active and any(answer(u) == answer(proposal) for u in ranked)

    def score(x):
        return f1(answer(x), gold)

    result = {
        "rank": score(first),
        "graph": score(original),
        "only_cases": score(proposal),
        "cases_rank": score(proposal if active else first),
        "closed": score(proposal if inside else original),
        "transfer": score(selected),
    }
    for row, k in [(r, "rank"), (choice, "graph")]:
        if not math.isclose(row["metrics"]["f1"], result[k], abs_tol=1e-9):
            raise ValueError("Inconsistent baseline F1")
    return result, {
        "active": active,
        "outside": active and not inside,
        "ranked_answer": answer(first),
        "qwen_answer": answer(original),
        "answers": answer(selected),
        "start": selected["start"] if selected else None,
        "path": selected["path"] if selected else [],
    }


def score_runs(base, cfg, folder, split, source="set", prompt="graph"):
    seeds = cfg["seeds"]
    progress = Progress(
        "paired " + prompt, sum(1 for _ in read(folder / "evidence.jsonl"))
    )

    def rows():
        streams = [
            read(base / split / f"{m}-{s}.jsonl")
            for s in seeds
            for m in (source, prompt)
        ]
        items = zip(
            select_questions(base, cfg, split, True),
            read(folder / "evidence.jsonl"),
            *streams,
            strict=True,
        )
        for i, (q, ev, *records) in enumerate(items, 1):
            if ev["qid"] != q["id"]:
                raise ValueError("Wrong evidence ID")
            for s, r, c in zip(seeds, records[::2], records[1::2], strict=True):
                if (q["id"], q["question"], q["answers"]) != (
                    r["qid"],
                    r["question"],
                    r["gold"],
                ):
                    raise ValueError("Mismatched source data")
                scores, detail = compare(r, c, ev["proposal"], set(q["answers"]))
                yield dict(
                    qid=r["qid"], cluster=key(q)[0], seed=s, scores=scores, **detail
                )
            progress.update(i)

    target = folder / f"{prompt}_decisions.jsonl"
    write_result(target, rows())
    summarize(target, len(seeds), folder / f"{prompt}_scores.csv")


def summarize(path, nseed, target):
    cols = ["rank", "graph", "only_cases", "cases_rank", "closed", "transfer"]
    comparisons = [
        ("transfer", "graph"),
        ("transfer", "cases_rank"),
        ("transfer", "only_cases"),
        ("transfer", "closed"),
        ("graph", "rank"),
    ]
    mat, clusters, flags = [], [], []
    for row in read(path):
        mat.append([row["scores"][c] for c in cols])
        clusters.append(row["cluster"])
        flags.append([row["active"], row["outside"]])
    arr = np.array(mat).reshape(-1, nseed, len(cols)).mean(1)
    ids = clusters[::nseed]
    delta = np.column_stack(
        [arr[:, cols.index(a)] - arr[:, cols.index(b)] for a, b in comparisons]
    )
    ci = paired(delta, ids, 10000)
    report(
        f"n={len(ids)}, clusters={len(set(ids))}, active={np.mean(flags, 0)[0]:.2%}, outside={np.mean(flags, 0)[1]:.2%}"
    )
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "method",
                "questions",
                "F1_or_delta",
                "low95",
                "high95",
                "improved",
                "worse",
                "tied",
            ]
        )
        for c, m in zip(cols, arr.mean(0)):
            w.writerow([c, len(ids), m, "", "", "", "", ""])
            report(f"{c:22s} F1 {m:.2%}")
        for i, (a, b) in enumerate(comparisons):
            d = delta[:, i]
            up = int((d > 1e-9).sum())
            down = int((d < -1e-9).sum())
            lo, hi = ci[:, i]
            w.writerow(
                [
                    a + "-" + b,
                    len(ids),
                    d.mean(),
                    lo,
                    hi,
                    up,
                    down,
                    len(ids) - up - down,
                ]
            )
            report(
                f"{a}-{b} {100 * d.mean():+.2f} pp [{100 * lo:+.2f}, {100 * hi:+.2f}] better={up} worse={down}"
            )


def run(base, split="validation", device="cuda"):
    cfg = json.loads((base / "outcomes.json").read_text("utf8"))
    if cfg.get("version") != 1 or cfg["name"] != base.name:
        raise ValueError("Expected a matching evidence run")
    if split == "test" and (
        cfg["limit"]
        or cfg["eval_limit"]
        or cfg["offset"]
        or not (base / "transfer/validation/graph_scores.csv").exists()
    ):
        raise ValueError("Run full validation first")
    if (cfg.get("sample") or "pattern_limit" in cfg) and split != "validation":
        raise ValueError("Sampled runs only support validation")
    if "graph" not in cfg["prompts"]:
        raise ValueError("The graph predictions are required")
    for m in ["graph", "set"]:
        for s in cfg["seeds"]:
            file = base / split / f"{m}-{s}.jsonl"
            if not file.is_file():
                raise FileNotFoundError(file)
    folder = base / "transfer" / split
    folder.mkdir(parents=True, exist_ok=True)
    report(
        f"{base} {split} | ranker={cfg['limit'] or 'all'} cases={cfg.get('pattern_limit', cfg['limit']) or 'all'} k=16 T=.02 threshold=.20"
    )
    write_result(folder / "evidence.jsonl", proposals(base, cfg, split, device))
    score_runs(base, cfg, folder, split)
    if "path_graph" in cfg["prompts"]:
        score_runs(base, cfg, folder, split, "path", "path_graph")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="runs/TAG/webqsp or runs/TAG/cwq")
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    torch.set_num_threads(2)
    run(args.folder, args.split, args.device)
