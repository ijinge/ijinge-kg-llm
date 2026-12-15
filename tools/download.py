"""Fetch public files from pinned manifest. Resume partial files. No credentials."""

import argparse, time, hashlib, json, concurrent.futures as cf
from pathlib import Path


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(row, offline=False):
    p = Path(row["path"])
    size = row["size"]
    url = row["url"]
    tmp = p.with_suffix(p.suffix + ".part")
    if not offline:
        p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_file():
        if p.stat().st_size != size or (row.get("sha256") and sha(p) != row["sha256"]):
            raise ValueError("existing file mismatch " + str(p))
        return
    if offline:
        raise FileNotFoundError(str(p))
    import requests

    print(f"[download] {p} ({size / 2**20:.1f} MiB)", flush=True)
    for i in range(5):
        try:
            offset = tmp.stat().st_size if tmp.exists() else 0
            if offset < size:
                with requests.Session() as s:
                    import os

                    u = url.replace(
                        "https://huggingface.co",
                        os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/"),
                    )
                    with s.get(
                        u,
                        headers={"Range": f"bytes={offset}-"} if offset else {},
                        stream=True,
                        timeout=(12, 50),
                    ) as r:
                        r.raise_for_status()
                        if r.status_code == 206 and not r.headers.get(
                            "Content-Range", ""
                        ).startswith(f"bytes {offset}-"):
                            raise ValueError("bad range")
                        with tmp.open("ab" if r.status_code == 206 else "wb") as f:
                            last = time.monotonic()
                            for chunk in r.iter_content(262144):
                                f.write(chunk)
                                if time.monotonic() - last >= 15:
                                    print(
                                        f"[progress] {p} {f.tell() / 2**20:.1f} / {size / 2**20:.1f} MiB",
                                        flush=True,
                                    )
                                    last = time.monotonic()
            if tmp.stat().st_size != size:
                raise ValueError("size mismatch")
            digest = sha(tmp)
            if row.get("sha256") and row["sha256"] != digest:
                raise ValueError("digest mismatch")
            tmp.rename(p)
            print(p, digest, flush=True)
            return
        except Exception as e:
            print(p, f"attempt {i + 1}/5", type(e).__name__, str(e)[:65], flush=True)
            time.sleep(i + 1)
    raise RuntimeError(p)


def select(jobs, groups, first_shard=False):
    return [
        r
        for r in jobs
        if r["group"] in groups
        and (
            not first_shard
            or r["group"] not in ("train", "validation")
            or r["path"].endswith("0000.parquet")
        )
    ]


def main():
    jobs = json.loads(Path("configs/files.json").read_text("utf8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=sorted({r["group"] for r in jobs}))
    parser.add_argument(
        "--first-shard",
        action="store_true",
        help="Only shard 0000 for each training/validation dataset",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check size and SHA-256 locally without fetching",
    )
    a = parser.parse_intermixed_args()
    selected = select(jobs, a.groups, a.first_shard)
    missing = [row for row in selected if not Path(row["path"]).is_file()]
    print(
        f"Checking {len(selected)} files. Missing {len(missing)} ({sum(r['size'] for r in missing) / 2**20:.1f} MiB before resuming).",
        flush=True,
    )
    if a.check and missing:
        for row in missing:
            print("Missing:", row["path"])
        raise SystemExit(
            "Offline check failed. Supply the missing files or rerun without --check."
        )
    with cf.ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda row: fetch(row, a.check), selected))
    print("All selected files verified.", flush=True)


if __name__ == "__main__":
    main()
