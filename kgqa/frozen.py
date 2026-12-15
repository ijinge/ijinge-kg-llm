"""Training-free one-encoder baseline: rank directed paths with frozen E5."""

import argparse, json
from pathlib import Path
import torch
from .data import schema, read
from .encoder import Encoder, pathtext
from .graph import Graph
from evaluation.score import metric
import numpy as np


@torch.no_grad()
def rank(q, seeds, g, enc, H, width, K, cap):
    query = "query: " + q
    enc.ensure([query])
    z = enc.vec(query)
    beam = [(s, (), {(s,)}) for s in seeds]
    completed = []
    for depth in range(H):
        candidates = [
            (s, prefix + (r,), rows)
            for s, prefix, rows in beam
            for r in g.relations(rows)
        ]
        if not candidates:
            break
        txt = [
            "passage: " + pathtext(u, g.schema.get("types", {}))
            for s, u, _ in candidates
        ]
        enc.ensure(txt)
        sims = []
        for i in range(0, len(txt), 512):
            sims.extend((enc.stack(txt[i : i + 512]) @ z).tolist())
        best = sorted(
            range(len(candidates)), key=lambda j: (-sims[j], candidates[j][:2])
        )[:width]
        beam = []
        for j in best:
            s, u, prev = candidates[j]
            rows = g.step(prev, u[-1], [cap])
            beam.append((s, u, rows))
            completed.append((-sims[j], s, u, sorted({b[-1] for b in rows})))
    return sorted(completed)[:K]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["webqsp", "cwq", "domain"])
    p.add_argument("--tag", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--H", type=int, default=4)
    p.add_argument("--beam", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    if a.limit and a.test:
        raise ValueError("only full test split allowed")
    torch.set_num_threads(4)
    enc = Encoder("e5", "cuda" if torch.cuda.is_available() else "cpu")
    folder = Path("runs") / a.tag / a.name / "frozen_e5"
    folder.mkdir(exist_ok=False, parents=True)
    (folder / "config.json").write_text(json.dumps(vars(a), indent=2))
    for split in ["validation", "test"] if a.test else ["validation"]:
        scores = []
        with (folder / (split + ".jsonl")).open("w", encoding="utf8") as f:
            for row in read(a.name, split, a.limit):
                g = Graph(row["graph"], schema(a.name))
                out = rank(
                    row["question"], row["seeds"], g, enc, a.H, a.beam, a.k, 250000
                )
                paths = [x[-1] for x in out]
                scores.append(metric(set(row["answers"]), paths, a.k))
                f.write(
                    json.dumps(
                        dict(
                            dataset=a.name,
                            qid=row["id"],
                            paths=paths,
                            routes=[x[1:3] for x in out],
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        result = dict(
            zip(["f1", "first_set_precision", "recall"], np.mean(scores, 0).tolist())
        )
        (folder / (split + "_scores.json")).write_text(json.dumps(result, indent=2))
        print(split, len(scores), result)


if __name__ == "__main__":
    main()
