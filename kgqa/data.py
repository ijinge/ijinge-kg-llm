import json, hashlib
from pathlib import Path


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

    files = sorted(Path("data", split).glob(name + "*.parquet"))
    if not files:
        raise FileNotFoundError(name + " " + split)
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


from functools import lru_cache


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
