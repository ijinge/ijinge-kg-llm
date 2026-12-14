"""Verify CUDA, Python, git checkout data and optional domain splits."""

import json, platform, sys
from pathlib import Path


def main():
    import torch

    print(
        "Python",
        sys.version.split()[0],
        platform.system(),
        torch.__version__,
        "CUDA",
        torch.version.cuda,
    )
    if __package__:
        from .cuda_diagnostic import inspect
    else:
        from cuda_diagnostic import inspect

    try:
        if torch.version.cuda is None:
            raise RuntimeError("This PyTorch installation has no CUDA runtime.")
        torch.cuda.init()
        count = torch.cuda.device_count()
        if count == 0:
            raise RuntimeError("No visible CUDA devices.")
        for dev in range(count):
            a = torch.ones(16, 16, device=f"cuda:{dev}")
            if (a @ a).sum().item() != 4096:
                raise RuntimeError(f"GPU {dev} failed the matrix check.")
            print(
                dev,
                torch.cuda.get_device_name(dev),
                round(torch.cuda.get_device_properties(dev).total_memory / 2**30, 2),
                "GiB",
            )
    except (RuntimeError, AssertionError, OSError) as exc:
        print(f"CUDA check failed: {exc}", flush=True)
        inspect()
        raise SystemExit(1) from None
    if "--diagnose" in sys.argv:
        inspect()
    if "--domain" in sys.argv:
        ids = set()
        clusters = set()
        for split in ["train", "validation", "test"]:
            rows = [
                json.loads(line)
                for line in Path(f"data/domain/{split}.jsonl")
                .read_text("utf-8-sig")
                .splitlines()
            ]
            assert rows and not any(
                r["id"] in ids or r["cluster"] in clusters for r in rows
            )
            assert len({r["id"] for r in rows}) == len(rows)
            for r in rows:
                assert (
                    r["question"]
                    and r["answers"]
                    and all(len(e) == 3 for e in r["graph"])
                )
                assert all(isinstance(x, str) and x for x in r["seeds"] + r["answers"])
            ids.update(r["id"] for r in rows)
            clusters.update(r["cluster"] for r in rows)
            print(split, len(rows))


if __name__ == "__main__":
    main()
