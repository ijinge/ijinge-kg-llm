"""Evaluate frozen checkpoints from a completed matrix, without retraining."""

import argparse, json
from pathlib import Path
import torch
from .encoder import Encoder
from .model import Reasoner
from .graph import structural
from .run import evaluate
from .progress import report, set_job
from evaluation.score import run as score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    folder = Path("runs") / a.tag / a.name
    plan = json.loads((folder / "matrix.json").read_text())
    jobs = []
    for arm in plan["arms"]:
        for seed in plan["seeds"]:
            job = folder / f"{arm}-{seed}"
            cfg = argparse.Namespace(**json.loads((job / "config.json").read_text()))
            if (
                cfg.limit
                or cfg.eval_limit
                or cfg.encoder != "e5"
                or not (job / "scores.json").exists()
            ):
                raise ValueError("complete E5 run required")
            jobs.append((job, cfg))
    torch.set_num_threads(4)
    enc = Encoder("e5", jobs[0][1].device)
    gold = jobs[0][0] / "test_gold.jsonl"
    pred = folder / "test_predictions.jsonl"
    with pred.open("wb") as out:
        for i, (job, cfg) in enumerate(jobs, 1):
            set_job(cfg.arm, cfg.seed)
            report(f"heldout {i}/{len(jobs)} {job.name}")
            done = job / "heldout.json"
            if not done.exists():
                model = Reasoner(enc.dim, cfg.hidden, structural(cfg)).to(cfg.device)
                model.load_state_dict(
                    torch.load(
                        job / "best.pt", weights_only=True, map_location=cfg.device
                    )
                )
                result = evaluate(cfg, model, enc, "test", job)
                done.write_text(json.dumps(result, indent=2))
            if gold.read_bytes() != (job / "test_gold.jsonl").read_bytes():
                raise ValueError("gold mismatch")
            out.write((job / "test_predictions.jsonl").read_bytes())
    report("scoring test, paired bootstrap reps=10000")
    score(gold, pred, folder / "test", jobs[0][1].k, plan["seeds"], plan["arms"], 10000)


if __name__ == "__main__":
    main()
