"""python pilot.py INPUT_TRAIN_DIR OUT [--raw DATA_ROOT] [--n 1000]
INPUT_TRAIN_DIR contains webqsp*.parquet and cwq*.parquet (train only).
DATA_ROOT optional, as in ChatKBQA data directory. DuckDB 2.0.1, Python 3.12.
Structural pilot only. No LLM, no model fitting, no SPARQL, no test labels.
"""

from pathlib import Path
from collections import defaultdict, Counter, deque
from hashlib import sha256
from argparse import ArgumentParser
import csv, json, unicodedata
import duckdb


def key(q):
    return sha256(("kgqa-pilot-v1|" + q).encode()).hexdigest()


def norm(x):
    return " ".join(unicodedata.normalize("NFKC", str(x)).casefold().split())


def save(p, rows):
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def measure(ss, aa, edges):
    adj = defaultdict(list)
    for v, r, w in edges or []:
        adj[v].append(("+" + r, w))
        adj[w].append(("-" + r, v))
    flags = dict.fromkeys(
        [
            "reach",
            "fork",
            "deepfork",
            "rootfork",
            "branch_targets_differ",
            "multiple_bindings_proxy",
        ],
        0,
    )
    for s in set(ss or []):
        dist = {s: 0}
        pred = defaultdict(list)
        q = deque([s])
        while q:
            v = q.popleft()
            k = dist[v] + 1
            if k > 4:
                continue
            for r, w in adj[v]:
                if w not in dist:
                    dist[w] = k
                    q.append(w)
                if dist[w] == k:
                    pred[w].append((r, v))
        for a in set(aa or []) - {s}:
            if a not in dist:
                continue
            flags["reach"] = 1
            levels = []
            curr = {a}
            for _ in range(dist[a]):
                step = defaultdict(set)
                back = set()
                for w in curr:
                    for r, v in pred[w]:
                        step[r].add(w)
                        back.add(v)
                levels.append(step)
                curr = back
            for i, step in enumerate(reversed(levels)):
                if any(len(ws) > 1 for ws in step.values()):
                    flags["multiple_bindings_proxy"] = 1
            for i, step in enumerate(reversed(levels)):
                if len(step) > 1:
                    flags["fork"] = 1
                    flags["deepfork" if i else "rootfork"] = 1
                    if len({frozenset(ws) for ws in step.values()}) > 1:
                        flags["branch_targets_differ"] = 1
                    break
    return flags


def audit(root, out, raw, n):
    con = duckdb.connect()
    con.execute("set threads=1")
    con.execute("set memory_limit='4GB'")
    rows = []
    totals = []
    for ds in ("webqsp", "cwq"):
        files = [str(p) for p in sorted(root.glob(ds + "*.parquet"))]
        if not files:
            raise ValueError("missing " + ds)
        head = con.execute(
            "select id,question,q_entity,a_entity,answer from read_parquet(?)", [files]
        ).fetchall()
        ids = [row[0] for row in head]
        assert len(ids) == len(set(ids)) >= n
        c = dict(
            dataset=ds,
            files=len(files),
            N=len(ids),
            unique_questions=len(set(norm(x[1]) for x in head)),
            empty_seeds=sum(not x[2] for x in head),
            multi_seeds=sum(len(set(x[2] or [])) > 1 for x in head),
            empty_answers=sum(not x[3] for x in head),
            multi_answers=sum(len(set(x[3] or [])) > 1 for x in head),
        )
        if raw:
            if ds == "webqsp":
                rawdata = json.loads(
                    (raw / "WebQSP/origin/WebQSP.train.json").read_text("utf-8-sig")
                )["Questions"]
                rid = {x["QuestionId"] for x in rawdata}
            else:
                rawdata = json.loads(
                    (raw / "CWQ/origin/ComplexWebQuestions_train.json").read_text(
                        "utf-8-sig"
                    )
                )
                rid = {x["ID"] for x in rawdata}
            c.update(
                raw_train=len(rid),
                shared=len(rid & set(ids)),
                only_raw=len(rid - set(ids)),
            )
            c["cwq_answer_text_disjoint"] = ""
            if ds == "cwq":
                names = {
                    x["ID"]: {norm(z["answer"]) for z in x.get("answers", [])}
                    for x in rawdata
                }
                c["cwq_answer_text_disjoint"] = sum(
                    names[x[0]].isdisjoint({norm(s) for s in x[4]})
                    for x in head
                    if x[0] in names
                )
        chosen = sorted(ids, key=key)[:n]
        con.execute(
            "create or replace temp table sample_ids as select unnest(?) as id",
            [chosen],
        )
        cur = con.execute(
            "select id,q_entity,a_entity,graph from read_parquet(?) semi join sample_ids using(id)",
            [files],
        )
        sample = []
        while chunk := cur.fetchmany(12):
            for i, seeds, targets, edges in chunk:
                sample.append(
                    dict(
                        dataset=ds,
                        qid=i,
                        empty_graph=int(not edges),
                        **measure(seeds, targets, edges),
                    )
                )
        assert len(sample) == n
        c["sample"] = n
        for k in list(sample[0])[2:]:
            c[k] = sum(z[k] for z in sample)
        rows.extend(sorted(sample, key=lambda z: z["qid"]))
        totals.append(c)
        print(c, flush=True)
    save(out / "pilot_by_question.csv", rows)
    save(out / "pilot_summary.csv", totals)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    audit(a.root, a.out, a.raw, a.n)
