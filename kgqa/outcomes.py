"""Train and evaluate the answer-set ranker. Test runs load a frozen checkpoint."""

import argparse
import hashlib
import json
import sqlite3
import zlib
from pathlib import Path

import numpy as np
import torch

from .data import count, read, schema
from .denotation import SetRanker, candidates, f1, pool_scores, targets
from .encoder import Encoder
from .progress import Progress, report


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def rows(name, split, limit, enc, depth, width, *, allow_reverse=False):
    sc = schema(name)
    if allow_reverse and split == "train":
        raise ValueError("The reversal control changes inference only")
    version = digest(
        [
            "exec1-reverse" if allow_reverse else "exec1",
            depth,
            width,
            enc.kind,
            enc.device,
            sc,
        ]
    )
    db = sqlite3.connect(f"data/outcomes-{name}-{version[:12]}.sqlite", timeout=90)
    db.execute(
        "CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, groups_blob BLOB)"
    )
    progress = Progress("graph " + split, count(name, split, limit))
    n_cached = 0
    try:
        for i, q in enumerate(read(name, split, limit), 1):
            args = q["question"], q["seeds"], q["graph"]
            k = digest([version, *args])
            hit = db.execute("select groups_blob from cache where k=?", (k,)).fetchone()
            if hit:
                groups = json.loads(zlib.decompress(hit[0]))
                n_cached += 1
            else:
                groups = candidates(
                    *args, sc, enc, depth, width, allow_reverse=allow_reverse
                )
                with db:
                    db.execute(
                        "insert or ignore into cache values (?,?)",
                        (
                            k,
                            zlib.compress(
                                json.dumps(groups, ensure_ascii=False).encode(), 1
                            ),
                        ),
                    )
            progress.update(i, f"cached={n_cached}")
            yield {
                "qid": q["id"],
                "cluster": q.get("cluster", q["id"]),
                "question": q["question"],
                "groups": groups,
                "gold": q["answers"],
            }
    finally:
        db.close()


def features(groups):
    x = np.asarray([r["x"] for g in groups for r in g["routes"]], dtype=np.float32)
    sizes = np.array([len(g["routes"]) for g in groups], dtype=np.int64)
    return x, sizes


def training_cases(stream):
    cases = []
    for row in stream:
        y = [
            targets(row["groups"], set(row["gold"]), name)
            for name in ("set", "path", "binary")
        ]
        if y[0] is not None:
            cases.append((*features(row["groups"]), *y))
    if not cases:
        raise ValueError("No candidates matching a training answer")
    return cases


def batch_loss(net, cases, mode):
    index = {"set": 2, "path": 3, "binary": 4}[mode]
    x = torch.from_numpy(np.concatenate([c[0] for c in cases]))
    sizes = torch.from_numpy(np.concatenate([c[1] for c in cases]))
    target = torch.from_numpy(np.concatenate([c[index] for c in cases]))
    logits = net(x)
    if mode != "path":
        owner = torch.arange(len(sizes)).repeat_interleave(sizes)
        logits = pool_scores(logits, owner, sizes)
    lengths = torch.tensor([len(c[index]) for c in cases])
    question = torch.arange(len(cases)).repeat_interleave(lengths)
    log_z = pool_scores(logits, question, lengths) + lengths.float().log()
    return (target * (log_z[question] - logits)).sum() / len(cases)


def fit(cases, mode, seed, epochs):
    # Keep this small network on CPU so that Qwen can use the GPU.
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = SetRanker(cases[0][0].shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    progress = Progress(f"train {mode} seed={seed}", epochs)
    for ep in range(epochs):
        order = rng.permutation(len(cases))
        for i in range(0, len(order), 32):
            batch = [cases[j] for j in order[i : i + 32]]
            opt.zero_grad(set_to_none=True)
            loss = batch_loss(net, batch, mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 5.0, error_if_nonfinite=True
            )
            opt.step()
        progress.update(ep + 1, f"last_batch={loss.item():.4f}")
    return net.eval()


@torch.no_grad()
def rank(groups, net, mode):
    if not groups:
        return []
    x, counts = features(groups)
    sizes = torch.from_numpy(counts)
    owner = torch.arange(len(sizes)).repeat_interleave(sizes)
    logits = net(torch.from_numpy(x)) if net is not None else torch.from_numpy(x[:, 12])
    scores = pool_scores(logits, owner, sizes)
    if mode == "path":
        scores += sizes.float().log()
    if mode == "semantic":
        scores = torch.full_like(scores, -torch.inf).scatter_reduce_(
            0, owner, logits, reduce="amax"
        )
    out = []
    for g, score, local in zip(groups, scores.tolist(), logits.split(counts.tolist())):
        best = g["routes"][local.argmax().item()]
        out.append(
            {
                "answers": g["answers"],
                "start": best["start"],
                "path": best["path"],
                "routes": len(g["routes"]),
                "score": score,
            }
        )
    return sorted(out, key=lambda z: -z["score"])


def metrics(ranked, gold, k=5):
    chosen = set(ranked[0]["answers"]) if ranked else set()
    gold = set(gold)
    if not gold:
        raise ValueError("Empty gold")
    union = set().union(*(g["answers"] for g in ranked[:k]))
    return {
        "f1": f1(chosen, gold),
        "precision": len(chosen & gold) / max(1, len(chosen)),
        "recall": len(chosen & gold) / len(gold),
        "recall_k": len(union & gold) / len(gold),
        "union_f1": f1(union, gold),
        "size": len(chosen),
    }


RANKERS = ("semantic", "binary", "path", "set")
# Each condition is a (retriever, prompt) pair. No change to the candidate generator.
PROMPTS = {
    "graph": ("set", "graph"),
    "names": ("set", "answers"),
    "semantic_graph": ("semantic", "graph"),
    "path_graph": ("path", "graph"),
    "binary_graph": ("binary", "graph"),
}


def model_for(folder, mode, seed, cases, cfg):
    if mode == "semantic":
        return None
    path = folder / f"{mode}-{seed}.pt"
    if not path.exists():
        if cases is None:
            raise FileNotFoundError(path)
        net = fit(cases, mode, seed, cfg["epochs"])
        temp = path.with_suffix(".tmp")
        torch.save(net.state_dict(), temp)
        temp.replace(path)
    state = torch.load(path, weights_only=True, map_location="cpu")
    net = SetRanker(state["net.0.weight"].shape[1])
    net.load_state_dict(state)
    return net.eval()


def write_result(path, records):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf8") as f:
        for r in records:
            print(json.dumps(r, ensure_ascii=False), file=f)
    temp.replace(path)


def scored(row, ranked, j=0):
    gold = set(row["gold"])
    selected = ranked[j : j + 1]
    m = metrics(selected, gold)
    m["pool_recall"] = len(
        set().union(*(set(z["answers"]) for z in ranked)) & gold
    ) / len(gold)
    m["best_available"] = max((f1(z["answers"], gold) for z in ranked), default=0)
    m.pop("recall_k")
    m.pop("union_f1")
    return {
        "qid": row["qid"],
        "cluster": row["cluster"],
        "selected": j if ranked else None,
        "metrics": m,
    }


def select_file(name, seed, directory, selector):
    from evaluation.score import read as read_json

    source, mode = PROMPTS[name]
    path = directory / f"{source}-{seed}.jsonl"
    progress = Progress(f"Qwen {name} seed={seed}", sum(1 for _ in read_json(path)))
    for i, row in enumerate(read_json(path), 1):
        ranked = row["ranked"]
        j = selector.choose(row["question"], ranked, mode)
        yield scored(row, ranked, j)
        progress.update(i, f"calls={selector.calls}")


def execute(a):
    from contextlib import ExitStack

    from evaluation.outcomes import summarize

    from .choose import Selector

    torch.set_num_threads(2)
    folder = Path("runs") / a.tag / a.name
    folder.mkdir(parents=True, exist_ok=True)
    split = "test" if a.heldout else "validation"
    out = folder / split
    record = folder / "outcomes.json"
    if a.heldout:
        cfg = json.loads(record.read_text("utf8"))
        if cfg["name"] != a.name or cfg.get("version") != 1:
            raise ValueError("Incompatible dataset or version")
        if (
            cfg["limit"]
            or cfg["eval_limit"]
            or cfg["offset"]
            or not (folder / "validation" / "scores.csv").is_file()
        ):
            raise ValueError("Complete training and validation are required for test")
    else:
        cfg = {k: v for k, v in vars(a).items() if k not in {"heldout", "tag"}}
        if not cfg.get("allow_reverse"):
            cfg.pop("allow_reverse", None)
        cfg["version"] = 1
        if record.exists() and json.loads(record.read_text("utf8")) != cfg:
            raise ValueError("Different experiment settings. Choose a new tag.")
        if not record.is_file() and any(folder.iterdir()):
            raise ValueError("Choose a new tag")
        record.write_text(json.dumps(cfg, indent=2), "utf8")
    out.mkdir(exist_ok=True)
    modes = [*RANKERS, *cfg["prompts"]]
    jobs = [(seed, m) for seed in cfg["seeds"] for m in modes]
    todo = [(s, m) for s, m in jobs if not (out / f"{m}-{s}.jsonl").exists()]
    if any(m in RANKERS for _, m in todo):
        enc = Encoder("e5", cfg["device"])

        def stream(split, limit):
            return rows(
                a.name,
                split,
                limit,
                enc,
                cfg["depth"],
                cfg["width"],
                allow_reverse=split != "train" and cfg.get("allow_reverse", False),
            )

        cases = None
        if not a.heldout and any(
            m in RANKERS[1:] and not (folder / f"{m}-{s}.pt").exists() for s, m in todo
        ):
            cases = training_cases(stream("train", cfg["limit"]))
            total = count(a.name, "train", cfg["limit"])
            report(f"Trainable questions {len(cases)}/{total}")
            (folder / "stats.json").write_text(
                json.dumps({"total": total, "used": len(cases)}, indent=2), "utf8"
            )
        nets = {
            (s, m): model_for(folder, m, s, cases, cfg) for s, m in todo if m in RANKERS
        }
        del cases
        # Store validation outputs per condition with all evidence needed for independent rescoring.
        import itertools

        evals = list(
            itertools.islice(stream(split, cfg["eval_limit"]), cfg["offset"], None)
        )
        if not evals:
            raise ValueError("No evaluation questions")
        for (seed, m), net in nets.items():

            def predictions(net=net, m=m):
                for row in evals:
                    ranked = rank(row["groups"], net, m)[: cfg["options"]]
                    yield dict(
                        **scored(row, ranked),
                        question=row["question"],
                        gold=row["gold"],
                        ranked=ranked,
                    )

            write_result(out / f"{m}-{seed}.jsonl", predictions())
            report(f"saved {m}-{seed} on {len(evals)} questions")
        enc.db.close()
        enc.vec.cache_clear()
        del enc, nets, evals
        if cfg["device"] == "cuda":
            torch.cuda.empty_cache()
    with ExitStack() as stack:
        if cfg["prompts"]:
            selector = Selector(a.name, stack)
            for seed, m in todo:
                if m in PROMPTS:
                    write_result(
                        out / f"{m}-{seed}.jsonl", select_file(m, seed, out, selector)
                    )
    summarize(out, cfg["seeds"], modes)
    report(f"saved {out / 'scores.csv'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=("webqsp", "cwq", "domain"))
    p.add_argument("--tag", required=True)
    p.add_argument("--limit", type=int, default=1024)
    p.add_argument("--eval-limit", type=int, default=160)
    p.add_argument(
        "--offset", type=int, default=0, help="Skip these first validation questions"
    )
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--options", type=int, default=10)
    p.add_argument("--seeds", nargs="+", type=int, default=[13, 37, 73])
    p.add_argument("--prompts", nargs="*", choices=list(PROMPTS), default=list(PROMPTS))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument(
        "--allow-reverse",
        action="store_true",
        help="Allow a relation immediately followed by its inverse at inference",
    )
    p.add_argument("--heldout", action="store_true")
    a = p.parse_args()
    if (
        min(a.limit, a.eval_limit, a.offset) < 0
        or min(a.epochs, a.depth, a.width) < 1
        or not 1 <= a.options <= 16
        or len(set(a.seeds)) != len(a.seeds)
        or len(set(a.prompts)) != len(a.prompts)
    ):
        p.error("Invalid settings")
    execute(a)


if __name__ == "__main__":
    main()
