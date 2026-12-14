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
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Verify PyTorch wheel and driver.")
    for dev in range(torch.cuda.device_count()):
        a = torch.ones(16, 16, device=f"cuda:{dev}")
        assert (a @ a).sum().item() == 4096
        print(
            dev,
            torch.cuda.get_device_name(dev),
            round(torch.cuda.get_device_properties(dev).total_memory / 2**30, 2),
            "GiB",
        )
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
