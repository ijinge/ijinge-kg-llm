import json, hashlib
from functools import lru_cache
from pathlib import Path


@lru_cache(None)
def manifest():
    return json.loads(Path("configs/files.json").read_text("utf8"))


def public_files(name, split, limit=0):
    files = sorted(
        Path(r["path"])
        for r in manifest()
        if r["group"] == split and Path(r["path"]).name.startswith(name)
    )
    if not files:
        raise ValueError(f"No files in manifest for {name} {split}")
    # Never silently train on an incomplete split after a small smoke run.
    if limit and split in ("train", "validation") and limit <= 256:
        files = files[:1]
    for file in files:
        if not file.is_file():
            raise FileNotFoundError(
                f"Missing {file}. Run .venv/bin/python tools/download.py {split} from the repository root."
            )
    return files


@lru_cache(None)
def count(name, split, limit):
    """Read Parquet metadata without materializing the graph or the answers."""
    if name == "domain":
        with open(f"data/domain/{split}.jsonl", "rb") as f:
            n = sum(1 for _ in f)
    else:
        import duckdb

        paths = [str(p) for p in public_files(name, split, limit)]
        with duckdb.connect() as con:
            n = con.execute("select count(*) from read_parquet(?)", [paths]).fetchone()[
                0
            ]
    return min(n, limit) if limit else n


def read(name, split, limit=0, meta=False):
    """Never load answer fields into the model input."""
    if name == "domain":
        with open(f"data/domain/{split}.jsonl", encoding="utf-8-sig") as f:
            for i, l in enumerate(f):
                if limit and i >= limit:
                    return
                z = json.loads(l)
                if meta:
                    z.pop("graph", None)
                z["dataset"] = name
                yield z
        return
    import duckdb

    files = public_files(name, split, limit)
    con = duckdb.connect()
    con.execute(
        "set threads=1; set memory_limit='2GB'; set preserve_insertion_order=true"
    )
    cols = "id,question,q_entity,a_entity" + ("" if meta else ",graph")
    n = 0
    try:
        for file in files:
            st = "select " + cols + " from read_parquet(?)"
            if limit:
                st += " limit " + str(limit - n)
            cur = con.execute(st, [str(file)])
            while chunk := cur.fetchmany(16):
                for row in chunk:
                    n += 1
                    yield dict(
                        dataset=name,
                        id=row[0],
                        question=row[1],
                        seeds=sorted(set(row[2] or [])),
                        answers=sorted(set(row[3] or [])),
                        graph=[] if meta else row[4] or [],
                    )
            if limit and n >= limit:
                return
    finally:
        con.close()


def key(q):
    return hashlib.sha256(
        json.dumps([q["id"], q["question"], q["seeds"]], ensure_ascii=False).encode()
    ).hexdigest()


@lru_cache(None)
def schema(name):
    cfg = json.loads(
        Path(
            "configs", ("domain" if name == "domain" else "freebase") + ".json"
        ).read_text("utf-8-sig")
    )

    if name != "domain":
        cfg.update(json.loads(Path("configs/ontology.json").read_text("utf8")))
    return cfg


def audit():
    import csv

    with open("logs/splits.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "dataset",
                "split",
                "count",
                "empty_seed",
                "empty_gold",
                "overlap_ids",
                "overlap_texts",
            ]
        )
        for n in ["webqsp", "cwq"]:
            ids = set()
            texts = set()
            for s in ["train", "validation", "test"]:
                qs = list(read(n, s, meta=True))
                ii = {q["id"] for q in qs}
                tt = {" ".join(q["question"].casefold().split()) for q in qs}
                assert len(ii) == len(qs)
                z = [
                    n,
                    s,
                    len(ii),
                    sum(not q["seeds"] for q in qs),
                    sum(not q["answers"] for q in qs),
                    len(ii & ids),
                    len(tt & texts),
                ]
                print(z)
                w.writerow(z)
                ids.update(ii)
                texts.update(tt)


if __name__ == "__main__":
    audit()
