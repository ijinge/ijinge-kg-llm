"""Read-only local dashboard. No Torch, network service or GPU context."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from .progress import bar


def read_json(path):
    try:
        return json.loads(path.read_text("utf8"))
    except (OSError, ValueError):
        return {}


def log_info(path):
    """Keep memory bounded even for large compiler or legacy Qwen logs."""
    try:
        with path.open("rb") as f:
            stat = os.fstat(f.fileno())
            header = f.readline(512).decode("utf8", "replace")
            f.seek(max(0, stat.st_size - 16384))
            lines = f.read().decode("utf8", "replace").strip().splitlines()
    except OSError:
        return {}, [], 0
    fields = dict(re.findall(r"(\w+)=(\S+)", header))
    return fields, lines, max(0, int(time.time() - stat.st_mtime))


def state(meta, lines, age):
    if not lines:
        return "等待日志"
    match = re.fullmatch(r"(?:launcher|worker)_exit=(\d+)", lines[-1])
    if match:
        return "完成" if match[1] == "0" else "失败 exit=" + match[1]
    if "pid" in meta and sys.platform.startswith("linux"):
        if not Path("/proc", meta["pid"]).exists():
            return "进程已退出，缺少结束标记"
        if lines[-1].startswith("Inputs ready."):
            return "等待子任务"
        return "运行中" if age < 300 else "进程仍在，5 分钟无新日志"
    if any("Traceback (most recent call last)" in line for line in lines):
        return "日志有异常"
    return "未核实进程"


def last_line(lines):
    for line in reversed(lines):
        if not line.startswith(("worker_exit=", "launcher_exit=")):
            return line[:200]
    return ""


def gpu_status():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
        if result.returncode:
            return (result.stderr or result.stdout).strip()[:180] or "nvidia-smi failed"
        cards = []
        for line in result.stdout.splitlines():
            index, name, util, used, total = line.split(", ")
            cards.append(f"GPU {index} {name}  {util}%  {used}/{total} MiB")
        return "\n".join(cards)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return "GPU 信息不可用，继续显示实验进度"


def metrics(folder, heldout=False):
    cfg = read_json(folder / "outcomes.json")
    if cfg:
        import csv

        target = folder / ("test" if heldout else "validation")
        names = ["semantic", "binary", "path", "set", *cfg["prompts"]]
        jobs = [
            target / f"{name}-{seed}.jsonl" for seed in cfg["seeds"] for name in names
        ]
        done = sum(f.is_file() for f in jobs)
        lines = [f"{bar(done, len(jobs))} 已保存 {done}/{len(jobs)}"]
        stats = read_json(folder / "stats.json")
        if stats:
            lines.append(f"可用于训练的问题 {stats.get('used')}/{stats.get('total')}")
        if (target / "scores.csv").is_file():
            with (target / "scores.csv").open(encoding="utf-8-sig") as f:
                scores = [
                    f"{r['condition']}={float(r['f1']):.4f}"
                    for r in csv.DictReader(f)
                    if r.get("seed") == "mean" and r.get("f1")
                ]
                if scores:
                    lines.append("答案集合 F1  " + "  ".join(scores))
        return lines
    plan = read_json(folder / "matrix.json")
    jobs = [
        folder / f"{arm}-{seed}"
        for seed in plan.get("seeds", [])
        for arm in plan.get("arms", [])
    ]
    if not jobs:
        jobs = sorted(
            p.parent
            for p in folder.glob("*-*/config.json")
            if re.fullmatch(r"[ABCDEFSUVPRT]-\d+", p.parent.name)
        )
    if not jobs:
        return []
    scores = {}
    current = []
    peak = 0
    stats = {}
    for job in jobs:
        result = read_json(job / ("heldout.json" if heldout else "scores.json"))
        score = result if heldout else result.get("validation", {})
        peak = max(peak, result.get("peak_MiB", 0))
        if "f1" in score:
            scores[job.name] = score["f1"]
        elif not heldout:
            try:
                rows = [
                    json.loads(s)
                    for s in (job / "epochs.jsonl").read_text("utf8").splitlines()
                ]
                if rows:
                    ep = rows[-1]
                    best = max(row["val"]["f1"] for row in rows)
                    current.append(
                        f"{job.name} epoch={ep['epoch']} loss={ep['train_loss']:.5f} "
                        f"val_F1={ep['val']['f1']:.4f} best={best:.4f}"
                    )
            except (OSError, ValueError, KeyError):
                pass
        if job.name.startswith("D-") and not stats:
            stats = read_json(job / "stats.json")
            if (
                not {"questions", "predicate_questions", "root", "later"}
                <= stats.keys()
            ):
                stats = {}
    phase = "测试" if heldout else "验证"
    total = len(jobs) if plan else "?"
    overall = bar(len(scores), total) + " " if plan else ""
    output = [
        f"{overall}{phase}已保存 {len(scores)}/{total}  F1 "
        + "  ".join(f"{key}={value:.4f}" for key, value in scores.items())
    ]
    if peak:
        output.append(f"已完成任务的 PyTorch 峰值显存 {peak:.1f} MiB")
    output.extend(current)
    if stats:
        n = stats["questions"]
        output.append(
            f"D 组训练集  可映射条件 {stats['predicate_questions']}/{n}  "
            f"监督位置可判定 {stats.get('supervised_observable_questions', '?')}/{n}  "
            f"关系掩码生效 {stats.get('supervised_mask_questions', '?')}/{n}  "
            f"仅继续标签 起点={stats['root']} 非起点={stats['later']}"
        )
        if "structural_contrast_questions" in stats:
            output.append(
                f"D 组  参与训练 {stats['train_questions']}/{n}  "
                f"降权补回 {stats['rescued_questions']}  "
                f"分叉后有标签 {stats['postfork_questions']}  "
                f"候选结构特征有差异 {stats['structural_contrast_questions']}/{n}"
            )
    return output


def dashboard(tag):
    lines = [f"{time.strftime('%F %T')}  TAG={tag}", gpu_status()]
    launcher = Path("logs", f"{tag}_launcher.log")
    meta, log, age = log_info(launcher)
    if log:
        lines.append(
            f"启动器 {meta.get('mode', '')}  {state(meta, log, age)}  {last_line(log)}"
        )
    for name in ("webqsp", "cwq", "domain"):
        folder = Path("runs", tag, name)
        worker = Path("logs", f"{tag}_{name}.log")
        info, tail, seconds = log_info(worker)
        if name == "domain" and not (folder.exists() or tail):
            continue
        if meta.get("session") and meta["session"] != info.get("session"):
            lines.append(f"\n{name}  本次尚无任务日志")
            continue
        lines.append(
            f"\n{name}  GPU {info.get('gpu', '?')}  {state(info, tail, seconds)}  {worker}"
        )
        if tail:
            lines.append(f"{seconds}s 前  {last_line(tail)}")
            if tail[-1].startswith("worker_exit=") and tail[-1] != "worker_exit=0":
                phase = next(
                    (s for s in reversed(tail) if re.match(r"^\[\d\d:", s)), ""
                )
                if phase:
                    lines.append("最近进度  " + phase[:180])
            if any("Traceback (most recent call last)" in s for s in tail):
                errors = [s for s in tail if re.match(r"^\w+(Error|Exception):", s)]
                if errors and errors[0] != last_line(tail):
                    lines.append(errors[0][:200])
        lines.extend(metrics(folder, meta.get("mode") in ("test", "evidence-test")))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", nargs="?", default=os.getenv("TAG"))
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=2)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("interval must be >= 1")
    tag = args.tag
    if not tag:
        launches = list(Path("logs").glob("*_launcher.log"))
        if not launches:
            parser.error("指定运行标签，例如 bash scripts/lab.sh watch smoke")
        tag = max(launches, key=lambda f: f.stat().st_mtime).stem.removesuffix(
            "_launcher"
        )
    try:
        while True:
            screen = dashboard(tag)
            if args.watch and sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            print(screen, flush=True)
            if not args.watch:
                return
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
