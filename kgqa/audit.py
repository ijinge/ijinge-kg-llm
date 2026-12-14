"""Audits only training subgraphs. Does not use the test or validation answers."""

from .data import read, schema
from .graph import Graph, labels
from collections import Counter
import csv, argparse, time


def run(name, limit, H, extra, cap):
    start = time.time()
    summary = Counter()
    path = f"logs/canon_{name}_train_{limit}_h{H}_d{extra}.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "id seed answer status paths root_continue_only later_continue_only n_end n_rel".split()
        )
        for i, q in enumerate(read(name, "train", limit)):
            g = Graph(q["graph"], schema(name))
            summary["questions"] += 1
            flags = set()
            for s, a, reason, paths in g.groups(
                q["seeds"], set(q["answers"]), H, extra, cap
            ):
                summary["groups"] += 1
                summary[reason] += 1
                tag = list(labels(list(paths)))
                root = any(not u and not z and r is None for u, z, r in tag)
                later = any(u and not z and r is None for u, z, r in tag)
                end = sum(z for u, z, r in tag)
                rel = sum(r is not None for u, z, r in tag)
                for k, v in zip(
                    ["root", "later", "end", "rel"], [root, later, end, rel]
                ):
                    if v:
                        flags.add(k + "_questions")
                w.writerow(
                    [q["id"], s, a, reason, len(paths), int(root), int(later), end, rel]
                )
            summary.update(flags)
            if (i + 1) % 50 == 0:
                print(
                    name,
                    i + 1,
                    round(time.time() - start, 1),
                    dict(summary),
                    flush=True,
                )
    print(name, summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--H", type=int, default=4)
    p.add_argument("--extra", type=int, default=1)
    p.add_argument("--cap", type=int, default=100000)
    run(**vars(p.parse_args()))
