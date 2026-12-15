"""Compile relation patterns from training QA. Transfer only paths, never training entities."""

import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from .data import count, read, schema
from .denotation import clean_query, f1
from .encoder import Encoder
from .graph import Graph
from .progress import Progress


def execute(adj, start, path):
    ends = {start}
    for rel in path:
        ends = {t for e in ends for t in adj.get(e, {}).get(rel, ())}
        if not ends:
            break
    return frozenset(ends)


def shortest(adj, seed, gold, depth, cap=64):
    """Bounded deterministic traceback of shortest directed patterns to training targets."""
    dist = {seed: 0}
    prev = defaultdict(list)
    queue = deque([seed])
    while queue:
        e = queue.popleft()
        level = dist[e] + 1
        if level > depth:
            break
        for rel, ends in adj.get(e, {}).items():
            for t in ends:
                if t not in dist:
                    dist[t] = level
                    queue.append(t)
                if dist[t] == level:
                    prev[t].append((rel, e))

    def back(e):
        if e == seed:
            yield ()
        else:
            for rel, parent in sorted(prev[e]):
                for prefix in back(parent):
                    yield (*prefix, rel)

    seen = set()
    for target in sorted(gold.intersection(dist) - {seed}):
        for path in back(target):
            if path not in seen:
                yield path
                seen.add(path)
                if len(seen) >= cap:
                    return


def patterns(question, schema, depth):
    graph = Graph(question["graph"], schema)
    gold = set(question["answers"])
    weights = {}
    for seed in question["seeds"]:
        for path in shortest(graph.adj, seed, gold, depth):
            score = f1(execute(graph.adj, seed, path), gold)
            weights[path] = max(weights.get(path, 0), score)
    return sorted(weights.items(), key=lambda p: (-p[1], len(p[0]), p[0]))[:16]


def template(row):
    return "query: " + (clean_query(row["question"], row["seeds"]) or row["question"])


def compile_cases(name, limit, depth, folder, device):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    source = folder / "patterns.jsonl"
    if not source.exists():
        progress = Progress("train patterns", count(name, "train", limit))
        sc = schema(name)
        tmp = source.with_suffix(".tmp")
        with tmp.open("w", encoding="utf8") as f:
            for i, row in enumerate(read(name, "train", limit), 1):
                print(
                    json.dumps(
                        [row["id"], patterns(row, sc, depth)], ensure_ascii=False
                    ),
                    file=f,
                )
                progress.update(i)
        tmp.replace(source)
    with source.open(encoding="utf8") as f:
        cases = [json.loads(l) for l in f]
    train = list(read(name, "train", limit, meta=True))
    if [c[0] for c in cases] != [r["id"] for r in train]:
        raise ValueError("Incompatible training patterns")
    enc = Encoder("e5", device)
    try:
        vecs = embeddings(enc, train)
    finally:
        enc.db.close()
    np.save(folder / "vectors.npy", vecs)
    print(
        name,
        len(cases),
        "training questions;",
        sum(bool(c[1]) for c in cases),
        "with patterns",
    )


def embeddings(enc, rows):
    texts = [template(r) for r in rows]
    batches = []
    for i in range(0, len(texts), 512):
        part = texts[i : i + 512]
        enc.ensure(part)
        batches.append(enc.stack(part).cpu().numpy())
    return np.vstack(batches)


def query_key(row):
    return " ".join(row["question"].casefold().split())


def retrieve(similarities, train_keys, query, k=16):
    """Nearest training questions only, excluding exact questions and shared source IDs."""
    valid = []
    # Normally the top 64 suffice. Do not accidentally return fewer after exclusions.
    top = min(len(similarities), 4 * k)
    while top:
        if top == len(similarities):
            keys = np.arange(len(similarities))
        else:
            threshold = np.partition(similarities, -top)[-top]
            keys = np.flatnonzero(similarities >= threshold)
        valid = []
        for j in keys[np.argsort(-similarities[keys], kind="stable")]:
            parent, text = train_keys[j]
            if parent != query[0] and text != query[1]:
                valid.append((int(j), float(similarities[j])))
                if len(valid) == k:
                    return valid
        if top == len(similarities):
            break
        top = min(2 * top, len(similarities))
    return valid


def vote(graph, seeds, neighbors, temperature=0.02):
    """A question contributes only its best execution score per distinct answer set.

    Neighbors are (similarity, training id, [(relations,training quality),...]).
    Unexecutable patterns retain their mass in the denominator. The result
    measures weighted support, not a calibrated probability of correctness.
    """
    import math

    if not neighbors or not seeds:
        return None
    maximum = max(x[0] for x in neighbors)
    scores = defaultdict(float)
    witnesses = {}
    supporters = defaultdict(list)
    cache = {}
    total = 0.0
    for sim, qid, paths in neighbors:
        weight = math.exp((sim - maximum) / temperature)
        total += weight
        local = {}
        for path, quality in paths:
            for start in sorted(set(seeds)):
                key = (start, tuple(path))
                if key not in cache:
                    cache[key] = execute(graph.adj, *key)
                answer = cache[key]
                if not answer or answer == {start}:
                    continue
                if answer not in local or quality > local[answer][0]:
                    local[answer] = (quality, key)
        for answer, (value, key) in local.items():
            scores[answer] += weight * value
            supporters[answer].append(qid)
            if answer not in witnesses or weight * value > witnesses[answer][0]:
                witnesses[answer] = (weight * value, key)
    if not scores:
        return None
    answer = max(scores, key=scores.get)
    start, path = witnesses[answer][1]
    return {
        "start": start,
        "path": list(path),
        "answers": sorted(answer),
        "support": scores[answer] / total,
        "source_ids": supporters[answer],
    }


def decide(proposal, fallback, threshold=0.2):
    """Lazy fallback for live deployment. Replay can pass a saved Qwen decision."""
    if proposal and proposal["support"] > threshold:
        return proposal
    return fallback()
