import json, sqlite3, hashlib
from .data import read, schema, key, count
from .progress import Progress
from .graph import Graph, extended
from .views import cache, parse
from .encoder import reltext, pathtext
from collections import Counter


def fields(g, q, items):
    return (
        ["query: " + q["question"]]
        + ["passage: " + s for s in q["seeds"]]
        + ["query: " + i["text"] for i in items]
        + [
            "passage: " + reltext(r)
            for r in sorted(set(r for d in g.adj.values() for r in d))
        ]
    )


def content(q, views, mode):
    if mode == "off":
        return []
    if key(q) not in views:
        raise ValueError(
            "missing local LLM views for "
            + q["id"]
            + "; run python -m kgqa.views first"
        )
    row = views[key(q)]
    return (
        parse(json.loads(row["raw"]), q["question"], schema(q.get("dataset", "webqsp")))
        if row.get("valid")
        else []
    )


def build(q, items, enc, cfg, sc):
    g = Graph(q["graph"], sc)
    groups = list(g.groups(q["seeds"], set(q["answers"]), cfg.H, cfg.extra, cfg.cap))
    descriptions = {
        p: "passage: " + pathtext(p, sc.get("types", {}))
        for s, a, t, paths in groups
        for p in paths
    }
    enc.ensure(fields(g, q, items) + list(descriptions.values()))
    query = enc.vec("query: " + q["question"])
    sims = {}
    paths = list(descriptions)
    for i in range(0, len(paths), 256):
        part = paths[i : i + 256]
        sims.update(
            zip(part, (enc.stack([descriptions[p] for p in part]) @ query).tolist())
        )
    groups = [
        (s, a, t, [(p, x, sims[p]) for p, x in paths.items()])
        for s, a, t, paths in groups
    ]
    # Group identical binding masks. Store each prefix only once per question and seed.
    states = []
    structure = []
    seen = set()
    for seed, a, status, candidates in groups:
        for path, x, y in candidates:
            for j in range(len(path) + 1):
                prefix = path[:j]
                if (seed, prefix) in seen:
                    continue
                seen.add((seed, prefix))
                rows = g.replay(seed, prefix)
                masks, rho = g.features(rows, items)
                cnt = Counter(tuple(m) for m in masks)
                rels = g.relations(rows)
                states.append((seed, prefix, rels, list(cnt.items()), rho))
                if extended(cfg):
                    structure.append(g.neighborhood(rows, rels))
    return dict(
        id=q["id"],
        question=q["question"],
        items=items,
        groups=groups,
        states=states,
        structure=structure,
    )


def prepare(cfg, enc):
    sc = schema(cfg.name)
    views = cache(cfg.name, "train") if cfg.views != "off" else {}
    token = [
        cfg.name,
        cfg.H,
        cfg.extra,
        cfg.cap,
        cfg.encoder,
        cfg.device,
        cfg.views,
        sc,
        "prepare-v3-structure" if extended(cfg) else "prepare-v2",
    ]
    tag = hashlib.sha256(json.dumps(token, sort_keys=True).encode()).hexdigest()[:16]
    db = sqlite3.connect(f"data/train-{tag}.sqlite")
    db.execute(
        "create table if not exists records (k text primary key, body blob not null)"
    )
    ids = []
    import zlib

    progress = Progress("prepare train", count(cfg.name, "train", cfg.limit))
    for i, q in enumerate(read(cfg.name, "train", cfg.limit)):
        items = content(q, views, cfg.views)
        k = hashlib.sha256(
            json.dumps(
                [key(q), q["answers"], q["graph"], items], ensure_ascii=False
            ).encode()
        ).hexdigest()
        ids.append(k)
        if not db.execute("select 1 from records where k=?", (k,)).fetchone():
            row = build(q, items, enc, cfg, sc)
            with db:
                db.execute(
                    "insert into records values(?,?)",
                    (k, zlib.compress(json.dumps(row, ensure_ascii=False).encode(), 1)),
                )
        progress.update(i + 1)

    def get(k):
        return json.loads(
            zlib.decompress(
                db.execute("select body from records where k=?", (k,)).fetchone()[0]
            )
        )

    return ids, get
