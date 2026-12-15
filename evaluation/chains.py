"""Post-hoc validation only. Accept single-topic, unbranched Freebase relation chains.

Reference queries never enter retrieval, ranking, checkpoint selection or Qwen.
A chain match ignores the language filter and the benchmark's anti-reflexive
filter. It does not certify general SPARQL equivalence or uniqueness of a proof.
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from kgqa.data import read as questions
from kgqa.data import schema
from kgqa.outcomes import PROMPTS, RANKERS

from .score import paired, read

NODE = r"(?:ns:[mg]\.[A-Za-z0-9_]+|\?\w+)"
TRIPLE = re.compile(rf"({NODE})\s+ns:([\w.]+)\s+({NODE})\s*\.")
HEADER = re.compile(
    r"(?:PREFIX\s+ns:\s*<http://rdf\.freebase\.com/ns/>\s*)?SELECT\s+(?:DISTINCT\s+)?\?x\s+WHERE\s*\{([^{}]+)\}\s*",
    re.IGNORECASE,
)
ANTI = re.compile(rf"FILTER\s*\(\s*\?x\s*!=\s*{NODE}\s*\)\s*\.?", re.IGNORECASE)
LANG = re.compile(
    r"""FILTER\s*\(\s*!isLiteral\(\?x\)\s*(?:OR|\|\|)\s*lang\(\?x\)\s*=\s*['"]{2}\s*(?:OR|\|\|)\s*langMatches\(lang\(\?x\),\s*['"]en['"]\)\s*\)\s*\.?""",
    re.IGNORECASE,
)


def chain(query, aliases):
    parsed = HEADER.fullmatch(query.strip())
    if not parsed:
        return None
    body = LANG.sub("", ANTI.sub("", parsed.group(1)))
    triples = TRIPLE.findall(body)
    if not triples or TRIPLE.sub("", body).strip():
        return None
    adj = defaultdict(list)
    for a, r, b in triples:
        adj[a].append((b, "+" + r))
        adj[b].append((a, "-" + r))
    topics = [node for node in adj if node.startswith("ns:")]
    if len(topics) != 1 or len(adj.get("?x", [])) != 1:
        return None
    node = topics[0]
    seen = set()
    path = []
    while node != "?x":
        seen.add(node)
        options = [(v, r) for v, r in adj[node] if v not in seen]
        if len(options) != 1:
            return None
        node, r = options[0]
        path.append(aliases.get(r, r))
    return tuple(path) if len(triples) == len(path) else None


def reference(name, origin, limit):
    aliases = schema(name)["aliases"]
    if name == "webqsp":
        raw = json.loads(
            (origin / "WebQSP/origin/WebQSP.train.json").read_text("utf-8-sig")
        )
        refs = {r["QuestionId"]: r for r in raw["Questions"]}
    elif name == "cwq":
        raw = json.loads(
            (origin / "CWQ/origin/ComplexWebQuestions_dev.json").read_text("utf-8-sig")
        )
        refs = {r["ID"]: r for r in raw}
    else:
        raise ValueError("Expected a benchmark validation split")
    for q in questions(name, "validation", limit, True):
        qid = q["id"]
        if qid not in refs:
            raise ValueError("Missing validation reference: " + qid)
        row = refs[qid]
        paths = set()
        if len(q["seeds"]) == 1:
            seed = q["seeds"][0]
            if name == "webqsp":
                for p in row["Parses"]:
                    a = p["AnnotatorComment"]
                    if (
                        p.get("TopicEntityName") == seed
                        and a["ParseQuality"] == "Complete"
                        and a["QuestionQuality"] == "Good"
                    ):
                        paths.add(chain(p["Sparql"], aliases))
            else:
                paths.add(chain(row["sparql"], aliases))
        paths.discard(None)
        if paths:
            yield qid, (seed, paths, row.get("webqsp_ID") or qid)


def evaluate(folder, origin):
    cfg = json.loads((folder / "outcomes.json").read_text("utf8"))
    name, seeds = cfg["name"], cfg["seeds"]
    out = folder / "validation"
    refs = dict(reference(name, origin, cfg["eval_limit"]))
    modes = [*RANKERS, *cfg["prompts"]]
    first = list(read(out / f"set-{seeds[0]}.jsonl"))
    ids = [r["qid"] for r in first]
    eligible = [qid for qid in ids if qid in refs]
    if not eligible or len(ids) != len(set(ids)):
        raise ValueError("No alignable questions or duplicate IDs")
    print(
        name,
        "eligible",
        len(eligible),
        "of",
        len(ids),
        "min hops",
        dict(Counter(min(map(len, refs[q][1])) for q in eligible)),
    )
    groups = [refs[q][2] for q in eligible]
    result = {}
    with (out / "chains.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "condition",
                "eligible",
                "total",
                "chain_match",
                "pool_coverage",
                "answer_f1",
                "chain_low95",
                "chain_high95",
            ]
        )
        for mode in modes:
            source = PROMPTS[mode][0] if mode in PROMPTS else mode
            per_seed = []
            for s in seeds:
                run = []
                choices = read(out / f"{mode}-{s}.jsonl")
                ranked = read(out / f"{source}-{s}.jsonl")
                for qid, r, p in zip(ids, ranked, choices, strict=True):
                    if r["qid"] != qid or p["qid"] != qid:
                        raise ValueError("Mismatched output IDs")
                    if qid not in refs:
                        continue
                    seed, paths, _ = refs[qid]
                    hits = [
                        v["start"] == seed and tuple(v["path"]) in paths
                        for v in r["ranked"]
                    ]
                    j = p["selected"]
                    run.append(
                        [
                            hits[j] if j is not None else False,
                            any(hits),
                            p["metrics"]["f1"],
                        ]
                    )
                per_seed.append(run)
            mat = np.mean(per_seed, 0)
            result[mode] = mat
            w.writerow([mode, len(eligible), len(ids), *mat.mean(0), "", ""])
            print(mode, np.round(mat.mean(0), 4))
        for left, right in [
            ("graph", "set"),
            ("graph", "names"),
            ("graph", "semantic_graph"),
            ("set", "binary"),
            ("set", "path"),
            ("set", "semantic"),
        ]:
            if left in result and right in result:
                delta = result[left] - result[right]
                ci = paired(delta[:, :1], groups, 10000)[:, 0]
                w.writerow(
                    [left + "-" + right, len(eligible), len(ids), *delta.mean(0), *ci]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--origin", required=True, type=Path, help="ChatKBQA data directory")
    a = p.parse_args()
    evaluate(a.folder, a.origin)
