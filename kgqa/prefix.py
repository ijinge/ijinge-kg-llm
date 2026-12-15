"""Replay held-out, externally annotated prefixes with one frozen run."""

from argparse import ArgumentParser, Namespace
from pathlib import Path
from collections import defaultdict
import json, torch
from .graph import Graph
from .model import Reasoner
from .graph import structural
from .data import read, schema
from .encoder import Encoder
from .engine import State
from .views import cache
from .prepare import fields, content
from evaluation.score import read as lines


@torch.no_grad()
def replay(run, reference, split):
    cfg = Namespace(**json.loads((run / "config.json").read_text()))
    if split == "test" and not cfg.test and not (run / "heldout.json").is_file():
        raise ValueError("locked test run required")
    enc = Encoder(cfg.encoder, cfg.device)
    m = Reasoner(enc.dim, cfg.hidden, structural(cfg)).to(cfg.device)
    m.load_state_dict(
        torch.load(run / "best.pt", map_location=cfg.device, weights_only=True)
    )
    m.eval()
    sc = schema(cfg.name)
    views = cache(cfg.name, split)
    refs = defaultdict(list)
    for r in lines(reference):
        if r["dataset"] != cfg.name:
            raise ValueError("wrong dataset")
        if len(r["prefix"]) != r["depth"]:
            raise ValueError("inconsistent prefix length")
        refs[r["qid"]].append(r)
    out = run / (split + "_decisions.jsonl")
    with out.open("w", encoding="utf8") as f:
        for q in read(cfg.name, split, cfg.eval_limit):
            if q["id"] not in refs:
                continue
            g = Graph(q["graph"], sc)
            items = content(q, views, cfg.views) if cfg.arm not in "ABE" else []
            enc.ensure(fields(g, q, items))
            net = State(m, enc, q["question"], items, cfg.arm, cfg.fixed_gate)
            for r in refs.pop(q["id"]):
                if r["action"] not in ["go", "end"] or r["forced"] != "none":
                    continue
                u = tuple(r["prefix"])
                s = r["start"]
                if s not in q["seeds"]:
                    raise ValueError("bad start")
                rows = g.replay(s, u, [cfg.online_cap])
                rels = g.relations(rows)
                if not rels or len(u) >= cfg.H:
                    raise ValueError("reference must mark forced decisions")
                mask, rho = g.features(rows, net.items, cfg.arm not in "ABSEF")
                neighborhood = g.neighborhood(rows, rels) if structural(cfg) else None
                delta, pi, gate = net.step(
                    s, u, rels, mask, rho, neighborhood=neighborhood
                )
                z = dict(
                    dataset=cfg.name,
                    qid=q["id"],
                    pid=r["pid"],
                    arm=cfg.arm,
                    seed=cfg.seed,
                    delta=delta.sigmoid().item(),
                    top_relation=rels[pi.argmax().item()],
                    gate=gate.item(),
                    rho=rho,
                )
                f.write(json.dumps(z, ensure_ascii=False) + "\n")
    if refs:
        raise ValueError("unknown question IDs")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    replay(**vars(p.parse_args()))
