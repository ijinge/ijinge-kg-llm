"""Train one arm, select only by validation F1, and export ranking files."""

import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from .data import read, schema, count
from .progress import Progress, report, set_job
from .graph import Graph, path_labels, select_paths, structural
from .encoder import Encoder
from .prepare import prepare, fields, content
from .views import cache
from .engine import train_loss, search
from .model import Reasoner
from evaluation.score import metric


def dump(f, z):
    f.write(json.dumps(z, ensure_ascii=False) + "\n")


def feedback_counts(states, supervised, relations):
    observable = masked = False
    for seed, prefix, _, counts, rho in states:
        key = (seed, tuple(prefix))
        if key in supervised and rho[0] + rho[1] > 0:
            observable = True
        if key in relations and any(not all(mask) for mask, _ in counts):
            masked = True
    return observable, masked


def thresholds(cfg, ids, get, out):
    x = []
    y = []
    progress = Progress("thresholds", len(ids))
    for i, k in enumerate(ids, 1):
        for s, a, status, paths in get(k)["groups"]:
            for p, v, t in paths:
                x.append(v)
                y.append(t)
        progress.update(i)
    if not x:
        raise RuntimeError("no executable paths")
    tx = float(np.quantile(x, cfg.qx)) if cfg.qx else -1.0
    ty = float(np.quantile(y, cfg.qy)) if cfg.qy else -2.0
    stats = dict(
        tx=tx,
        ty=ty,
        candidates=len(x),
        questions=len(ids),
        kept=0,
        groups=0,
        empty=0,
        root=0,
        later=0,
        rel=0,
        end=0,
        view_questions=0,
        predicate_questions=0,
        observable_questions=0,
        supervised_observable_questions=0,
        supervised_mask_questions=0,
        reachable_questions=0,
        train_questions=0,
        strict_questions=0,
        rescued_questions=0,
        rescued_groups=0,
        postfork_questions=0,
        postfork_labels=0,
        structural_contrast_questions=0,
        structural_view_questions=0,
    )
    progress = Progress("labels", len(ids))
    with (out / "supervision.jsonl").open("w", encoding="utf8") as f:
        for i, k in enumerate(ids, 1):
            z = get(k)
            supervised, relations = set(), set()
            reachable = strict = postfork = contrast = False
            stats["view_questions"] += bool(z["items"])
            stats["predicate_questions"] += any("predicate" in m for m in z["items"])
            stats["observable_questions"] += any(
                rho[0] + rho[1] > 0 for *_, rho in z["states"]
            )
            for s, a, status, paths in z["groups"]:
                reachable |= bool(paths)
                kept, scale = select_paths(paths, cfg.arm, tx, ty, cfg.method)
                rescued = bool(kept) and scale < 1
                stats["rescued_groups"] += int(rescued)
                strict |= bool(kept) and not rescued
                stats["groups"] += 1
                stats["empty"] += int(not kept)
                stats["kept"] += len(kept)
                tags = list(path_labels(kept, cfg.arm, cfg.method))
                for u, b, r, w in tags:
                    if cfg.arm not in "ACVEF" and w < 1:
                        postfork = True
                        stats["postfork_labels"] += 1
                    supervised.add((s, u))
                    if r:
                        relations.add((s, u))
                    stats["end" if b else "rel" if r else "later" if u else "root"] += 1
                dump(
                    f,
                    dict(
                        id=z["id"],
                        seed=s,
                        answer=a,
                        status=status,
                        total=len(paths),
                        filtered=len(kept),
                        scale=scale if kept else 0.0,
                        tags=len(tags),
                    ),
                )
            stats["reachable_questions"] += reachable
            stats["train_questions"] += bool(supervised)
            stats["strict_questions"] += strict
            stats["rescued_questions"] += bool(supervised) and not strict
            stats["postfork_questions"] += postfork
            if structural(cfg):
                for (s, prefix, *_), (local, _) in zip(
                    z["states"], z["structure"], strict=True
                ):
                    if (s, tuple(prefix)) in relations and len(local) > 1:
                        if any(row != local[0] for row in local[1:]):
                            contrast = True
                            break
                stats["structural_contrast_questions"] += contrast
                stats["structural_view_questions"] += contrast and bool(z["items"])
            # Count only prefixes used by this training arm, before view dropout.
            if cfg.arm not in "ABSEF":
                observable, masked = feedback_counts(z["states"], supervised, relations)
                stats["supervised_observable_questions"] += observable
                stats["supervised_mask_questions"] += masked
            progress.update(i)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print("train labels", stats, flush=True)
    return tx, ty


@torch.no_grad()
def evaluate(cfg, net, enc, split, out=None):
    views = (
        cache(cfg.name, split) if cfg.views == "llm" and cfg.arm not in "ABE" else {}
    )
    sc = schema(cfg.name)
    net.eval()
    results = []
    times = []
    from contextlib import ExitStack

    with ExitStack() as stack:
        if out:
            gold, pred, paths = [
                stack.enter_context(
                    (out / f"{split}_{p}.jsonl").open("w", encoding="utf8")
                )
                for p in ("gold", "predictions", "paths")
            ]
        phase = ("export " if out else "eval ") + split
        progress = Progress(phase, count(cfg.name, split, cfg.eval_limit))
        for q in read(cfg.name, split, cfg.eval_limit):
            g = Graph(q["graph"], sc)
            items = content(q, views, cfg.views) if cfg.arm not in "ABE" else []
            enc.ensure(fields(g, q, items))
            start = time.perf_counter()
            ranking = search(net, enc, g, q["question"], q["seeds"], items, cfg)
            times.append((time.perf_counter() - start) * 1000)
            answers = [r["entities"] for r in ranking]
            truth = set(q["answers"])
            results.append(metric(truth, answers, cfg.k))
            if out:
                head = dict(dataset=cfg.name, qid=q["id"])
                dump(
                    gold,
                    dict(**head, gold=sorted(truth), cluster=q.get("cluster", q["id"])),
                )
                dump(pred, dict(**head, arm=cfg.arm, seed=cfg.seed, paths=answers))
                dump(paths, dict(**head, ranking=ranking, ms=times[-1]))
            progress.update(len(results))
    if not results:
        raise RuntimeError("no evaluation questions")
    return dict(
        n=len(results),
        **dict(
            zip(["f1", "first_set_precision", "recall"], np.mean(results, 0).tolist())
        ),
        p50_ms=float(np.percentile(times, 50)),
        p95_ms=float(np.percentile(times, 95)),
    )


def run(cfg):
    if cfg.method == "v1" and cfg.arm in "PRTEF":
        raise ValueError("P/R/T/E/F controls require --method=v2")
    if cfg.views == "off" and cfg.arm not in "ABE":
        raise ValueError(f"Arm {cfg.arm} requires a local LLM view cache")
    if cfg.encoder == "hash" and cfg.test:
        raise ValueError("hash diagnostic cannot score test")
    if cfg.test and (cfg.limit or cfg.eval_limit):
        raise ValueError("test requires complete splits")
    if (
        not 0 <= cfg.mask < 1
        or min(cfg.k, cfg.batch, cfg.epochs, cfg.beam, cfg.H, cfg.cap) < 1
    ):
        raise ValueError("bad config")
    if (
        not 0 <= cfg.qx <= 1
        or not 0 <= cfg.qy <= 1
        or cfg.extra < 0
        or min(cfg.limit, cfg.eval_limit) < 0
    ):
        raise ValueError("invalid threshold quantile, extra depth or sample limit")
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.set_num_threads(4)
    out = Path("runs") / cfg.tag / cfg.name / f"{cfg.arm}-{cfg.seed}"
    out.mkdir(exist_ok=False, parents=True)
    print(out, flush=True)
    (out / "config.json").write_text(json.dumps(vars(cfg), indent=2))
    set_job(cfg.arm, cfg.seed)
    if cfg.device == "cuda":
        report(f"CUDA {torch.cuda.get_device_name(0)} method={cfg.method}")
    enc = Encoder(cfg.encoder, cfg.device)
    ids, get = prepare(cfg, enc)
    tx, ty = thresholds(cfg, ids, get, out)
    net = Reasoner(enc.dim, cfg.hidden, structural(cfg)).to(cfg.device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr)
    best = -1.0
    stale = 0
    with (out / "epochs.jsonl").open("w", encoding="utf8") as f:
        for ep in range(cfg.epochs):
            t = time.time()
            net.train()
            rng = random.Random(cfg.seed + ep)
            order = ids.copy()
            rng.shuffle(order)
            total = 0.0
            used = 0
            progress = Progress(f"train epoch {ep + 1}/{cfg.epochs}", len(order))
            for i in range(0, len(order), cfg.batch):
                batch = order[i : i + cfg.batch]
                opt.zero_grad(set_to_none=True)
                active = False
                for k in batch:
                    loss = train_loss(net, enc, get(k), cfg, tx, ty)
                    if loss is None:
                        continue
                    if not torch.isfinite(loss):
                        raise FloatingPointError("loss")
                    (loss / len(batch)).backward()
                    total += loss.item()
                    used += 1
                    active = True
                if active:
                    torch.nn.utils.clip_grad_norm_(
                        net.parameters(), 5.0, error_if_nonfinite=True
                    )
                    opt.step()
                done = i + len(batch)
                progress.update(done, f"loss={total / done:.6f} used={used}")
            if not used:
                raise RuntimeError("no training labels for this arm")
            val = evaluate(cfg, net, enc, "validation")
            info = dict(
                epoch=ep + 1,
                train_loss=total / len(ids),
                train_used=used,
                val=val,
                seconds=time.time() - t,
            )
            print(info, flush=True)
            dump(f, info)
            f.flush()
            if val["f1"] > best:
                best = val["f1"]
                stale = 0
                torch.save(net.state_dict(), out / "best.pt")
            else:
                stale += 1
            report(
                f"epoch {ep + 1} val_F1={val['f1']:.4f} best={best:.4f} stale={stale}/{cfg.patience}"
            )
            if stale >= cfg.patience:
                break
    net.load_state_dict(
        torch.load(out / "best.pt", weights_only=True, map_location=cfg.device)
    )
    scores = {"validation": evaluate(cfg, net, enc, "validation", out)}
    if cfg.test:
        scores["test"] = evaluate(cfg, net, enc, "test", out)
    if cfg.device == "cuda":
        scores["peak_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    print(scores, flush=True)
    (out / "scores.json").write_text(json.dumps(scores, indent=2))


def options():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["webqsp", "cwq", "domain"])
    p.add_argument("--tag", required=True)
    p.add_argument("--arm", choices=list("ABCDEFSUVPRT"), default="D")
    p.add_argument("--method", choices=["v1", "v2"], default="v1")
    p.add_argument("--views", choices=["llm", "off"], default="llm")
    p.add_argument("--encoder", choices=["e5", "hash"], default="e5")
    p.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    for k, v in dict(
        seed=13,
        limit=0,
        eval_limit=0,
        H=4,
        extra=1,
        cap=100000,
        online_cap=250000,
        beam=10,
        k=5,
        epochs=20,
        patience=3,
        hidden=256,
        batch=16,
    ).items():
        p.add_argument("--" + k.replace("_", "-"), type=int, default=v)
    for k, v in dict(qx=0.25, qy=0.25, mask=0.0, lr=0.001, fixed_gate=None).items():
        p.add_argument("--" + k.replace("_", "-"), type=float, default=v)
    p.add_argument("--test", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run(options())
