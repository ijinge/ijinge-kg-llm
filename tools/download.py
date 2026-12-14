"""Fetch public files from pinned manifest. Resume partial files. No credentials."""

import requests, time, hashlib, json, sys, concurrent.futures as cf
from pathlib import Path


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(row):
    p = Path(row["path"])
    size = row["size"]
    url = row["url"]
    tmp = p.with_suffix(p.suffix + ".part")
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_file():
        if p.stat().st_size != size or (row.get("sha256") and sha(p) != row["sha256"]):
            raise ValueError("existing file mismatch " + str(p))
        return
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
                            for chunk in r.iter_content(262144):
                                f.write(chunk)
            if tmp.stat().st_size != size:
                raise ValueError("size mismatch")
            digest = sha(tmp)
            if row.get("sha256") and row["sha256"] != digest:
                raise ValueError("digest mismatch")
            tmp.rename(p)
            print(p, digest, flush=True)
            return
        except Exception as e:
            print(p, i, type(e).__name__, str(e)[:65], flush=True)
            time.sleep(i + 1)
    raise RuntimeError(p)


if __name__ == "__main__":
    jobs = json.loads(Path("configs/files.json").read_text("utf8"))
    with cf.ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, [j for j in jobs if j["group"] in sys.argv[1:]]))
