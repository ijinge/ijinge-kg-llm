"""Answer-blind candidate search. The only supervision used by the ranker is the training answer set."""

import math
import re
from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from .encoder import reltext
from .graph import Graph


@lru_cache(maxsize=32768)
def tokens(text):
    return frozenset(
        w.rstrip("s")
        for w in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())
        if w
        not in {
            "who",
            "which",
            "what",
            "the",
            "does",
            "of",
            "and",
            "is",
            "was",
            "a",
            "in",
            "to",
            "for",
            "by",
        }
    )


def clean_query(question, seeds):
    for s in sorted(seeds, key=len, reverse=True):
        question = re.sub(re.escape(s), " ", question, flags=re.IGNORECASE)
    return " ".join(question.split()).strip(" ?")


def relation_features(g, enc, question, seeds):
    rels = sorted({r for row in g.adj.values() for r in row})
    if not rels:
        return {}
    short = clean_query(question, seeds) or question
    texts = ["passage: " + reltext(r) for r in rels]
    queries = ["query: " + q for q in (question, short)]
    enc.ensure(queries + texts)
    sims = (enc.stack(texts) @ enc.stack(queries).T).cpu().numpy()
    relative = (sims - sims.mean(0)) / np.maximum(sims.std(0), 0.01)
    qtok = tokens(short)
    features = {}
    for r, (literal, masked) in zip(rels, relative.tolist()):
        tail = tokens(r.split(".")[-1].lstrip("+-"))
        overlap = len(tail & qtok) / math.sqrt(max(1, len(tail)))
        features[r] = (literal, masked, overlap, float(r[0] == "+"))
    return features


def proposals(g, seeds, evidence, depth, width, *, allow_reverse=False):
    """Propagate endpoint sets, keeping distinct frontiers at each hop for each topic."""
    for seed in sorted(set(seeds)):
        beam = [((), frozenset([seed]), 0.0)]
        for level in range(1, depth + 1):
            best = {}
            for path, nodes, total in beam:
                for r in sorted({r for e in nodes for r in g.adj.get(e, {})}):
                    if (
                        not allow_reverse
                        and path
                        and r[1:] == path[-1][1:]
                        and r[0] != path[-1][0]
                    ):
                        continue
                    a, b, overlap, _ = evidence[r]
                    score = total + (a + b) / 2 + overlap
                    best[path + (r,)] = (score, nodes)
            beam, visited = [], set()
            for p in sorted(best, key=lambda p: (-best[p][0], p)):
                score, nodes = best[p]
                ends = frozenset(t for e in nodes for t in g.adj[e].get(p[-1], ()))
                if not ends or ends == {seed}:
                    continue
                # Retain the route for outcome pooling even if the frontier was already visited.
                yield seed, p, ends, score / level
                if ends not in visited:
                    visited.add(ends)
                    beam.append((p, ends, score))
                if len(beam) >= width:
                    break
            if not beam:
                break


def candidates(
    question, seeds, triples, schema, enc, depth=4, width=12, *, allow_reverse=False
):
    """All model inputs come from the question, linked topics and graph."""
    g = Graph(triples, schema)
    evidence = relation_features(g, enc, question, seeds)
    paths = list(
        proposals(g, seeds, evidence, depth, width, allow_reverse=allow_reverse)
    )
    arrivals = defaultdict(set)
    for seed, p, ends, _ in paths:
        for e in ends:
            arrivals[e].add(seed)
    pool = {}
    for seed, p, ends, score in paths:
        feats = [evidence[r] for r in p]
        semantic = [
            value
            for col in zip(*feats)
            for value in (max(col), sum(col) / len(col), col[-1])
        ]
        # Short routes and machine IDs have different meanings in the two benchmarks.
        # Use them as learned features rather than as hard exclusion rules.
        feat = semantic + [
            score,
            len(p),
            len(set(p)) / len(p),
            math.log(len(ends)),
            sum(e.startswith(("m.", "g.")) for e in ends) / len(ends),
            len(ends.intersection(seeds)) / len(ends),
            sum(len(arrivals[e]) for e in ends) / (len(ends) * len(set(seeds))),
            sum(len(g.adj.get(e, {})) == 1 for e in ends) / len(ends),
        ]
        group = pool.setdefault(ends, {"answers": sorted(ends), "routes": []})
        group["routes"].append({"start": seed, "path": list(p), "x": feat})
    return list(pool.values())


def f1(answers, gold):
    return (
        2 * len(gold.intersection(answers)) / (len(answers) + len(gold))
        if gold
        else 0.0
    )


def targets(groups, gold, mode="set"):
    """Training only. Route count must not inflate the total mass assigned to an outcome."""
    quality = np.array([f1(g["answers"], gold) for g in groups], dtype=np.float32)
    if mode == "binary":
        quality = (quality > 0).astype(np.float32)
    if mode == "path":
        quality = np.repeat(quality, [len(g["routes"]) for g in groups])
    if not quality.size or quality.max() <= 0:
        return None
    # The total loss weight cannot exceed the best attained answer F1.
    return quality.max() * quality / quality.sum()


class SetRanker(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 32), nn.Tanh(), nn.Linear(32, 1, bias=False)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def pool_scores(logits, owner, sizes):
    """Stable log-mean-exp over routes with identical graph execution results."""
    peak = logits.new_full(sizes.shape, -torch.inf)
    peak.scatter_reduce_(0, owner, logits.detach(), reduce="amax", include_self=True)
    z = torch.zeros_like(peak).scatter_add_(0, owner, (logits - peak[owner]).exp())
    return peak + (z / sizes).log()
