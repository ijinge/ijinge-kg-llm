"""Sequential matrix execution. Only reuse complete, identical configurations."""

import argparse, sys, json, subprocess, itertools
from pathlib import Path
from evaluation.score import run as score
from .progress import report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["webqsp", "cwq", "domain"])
    p.add_argument("--tag", required=True)
    p.add_argument(
        "--arms", nargs="+", default=list("DSUCVAB"), choices=list("ABCDEFSUVPRT")
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[13, 37, 73])
    p.add_argument("--reps", type=int, default=10000)
    p.add_argument("extra_cfg", nargs="*")
    args, extra = p.parse_known_args()
    if args.extra_cfg:
        raise ValueError("use --option=value for training options")
    if any(not t.startswith("--") for t in extra):
        raise ValueError("use --option=value syntax")
    if any(t.split("=")[0] in ("--arm", "--seed", "--tag") for t in extra):
        raise ValueError("matrix controls arm,seed,tag")
    folder = Path("runs") / args.tag / args.name
    folder.mkdir(parents=True, exist_ok=True)
    setting = folder / "matrix.json"
    plan = dict(dataset=args.name, args=extra, arms=args.arms, seeds=args.seeds)
    if setting.exists():
        previous = json.loads(setting.read_text())
        if (
            previous["args"] != extra
            or previous["dataset"] != args.name
            or not set(previous["arms"]) <= set(args.arms)
            or not set(previous["seeds"]) <= set(args.seeds)
        ):
            raise ValueError("choose a new --tag for different settings")
    if not setting.exists() and any(folder.iterdir()):
        raise ValueError("use a new tag")
    setting.write_text(json.dumps(plan, indent=2))
    jobs = []
    for seed, arm in itertools.product(args.seeds, args.arms):
        base = folder / f"{arm}-{seed}"
        jobs.append(base)
        label = f"job {len(jobs)}/{len(args.seeds) * len(args.arms)} {base.name}"
        if (base / "scores.json").exists():
            report(label + " cached")
            continue
        report(label + " starting")
        if base.exists():
            from datetime import datetime

            base.rename(
                folder
                / (
                    base.name
                    + "-incomplete-"
                    + datetime.now().strftime("%Y%m%d-%H%M%S")
                )
            )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "kgqa.run",
                args.name,
                "--tag",
                args.tag,
                "--arm",
                arm,
                "--seed",
                str(seed),
            ]
            + extra,
            check=True,
        )
    k = json.loads((jobs[0] / "config.json").read_text())["k"]
    for split in ["validation", "test"] if "--test" in extra else ["validation"]:
        gold = jobs[0] / (split + "_gold.jsonl")
        pred = folder / (split + "_predictions.jsonl")
        with pred.open("wb") as f:
            for base in jobs:
                if (base / (split + "_gold.jsonl")).read_bytes() != gold.read_bytes():
                    raise ValueError("gold mismatch")
                f.write((base / (split + "_predictions.jsonl")).read_bytes())
        report(f"scoring {split}, paired bootstrap reps={args.reps}")
        score(gold, pred, folder / split, k, args.seeds, args.arms, args.reps)
        report(f"saved {folder / split / 'scores.csv'}")


if __name__ == "__main__":
    main()
