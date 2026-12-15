"""Local Qwen via llama-server. Cache by question and linked entities only."""

import argparse, json, re, time, os
from pathlib import Path
from .data import read, key, schema, count
from .progress import Progress

KINDS = ["topic", "target", "middle", "exclude", "required"]
PROMPT = """Extract the relation requested by a knowledge graph question. Do not answer.
Use the exact language and contiguous words of the question. Return one JSON object.
topic = linked topic mentions only. target = the requested relation, action or role (include nouns, verbs, kinship terms and direction words). middle = intermediary entities or types. exclude = explicit exclusions. required = other restrictions with their values, dates and entities. Keep the property together with its value. Each field is an array of verbatim quotes, or [].
Example question: Which actors starred in films directed by Jane Smith?
{"topic":["Jane Smith"],"target":["starred in"],"middle":["films"],"exclude":[],"required":["directed by Jane Smith"]}
Always extract a target when the question expresses a relation. No extra keys, explanations, answers or inferred facts."""


def port():
    return int(os.environ.get("KGQA_PORT", "18765"))


def view_file(name, split):
    import hashlib

    fingerprint = hashlib.sha256(PROMPT.encode()).hexdigest()[:10]
    return Path("data/views", name, split + "_" + fingerprint + ".jsonl")


def normalize(s):
    return " ".join(s.casefold().split())


def parse(raw, q, config):
    if not isinstance(raw, dict):
        raise ValueError("bad views")
    items = []
    for kind in KINDS:
        if not isinstance(raw.get(kind), list):
            raise ValueError("missing array " + kind)
        for text in raw[kind][:8]:
            if (
                not isinstance(text, str)
                or not text.strip()
                or normalize(text) not in normalize(q)
            ):
                continue
            item = dict(kind=kind, text=text.strip())
            matches = []
            for rule in config.get("predicates", []):
                if kind not in rule["kinds"]:
                    continue
                m = re.fullmatch(rule["pattern"], text.strip(), re.I)
                if not m:
                    continue
                p = {k: rule[k] for k in ("attr", "role", "op", "once")}
                p["value"] = m.expand(rule["value"])
                matches.append(p)
            if len(matches) == 1:
                item["predicate"] = matches[0]
            if item not in items:
                items.append(item)
    return items


def cache(name, split):
    p = view_file(name, split)
    if not p.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, p.read_text("utf8").splitlines())}


def generate(name, split, limit):
    data = cache(name, split)
    p = view_file(name, split)
    p.parent.mkdir(exist_ok=True, parents=True)
    config = schema(name)
    import requests

    session = requests.Session()
    session.trust_env = False
    url = f"http://127.0.0.1:{port()}/v1/chat/completions"
    progress = Progress("Qwen " + split, count(name, split, limit))
    reused = invalid = 0
    with p.open("a", encoding="utf8") as f:
        for i, q in enumerate(read(name, split, limit, True), 1):
            k = key(q)
            if k in data and data[k].get("valid"):
                reused += 1
                progress.update(i, f"cached={reused} invalid={invalid}")
                continue
            t = time.time()
            payload = {
                "messages": [
                    {"role": "system", "content": PROMPT},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {"question": q["question"], "linked": q["seeds"]},
                            ensure_ascii=False,
                        ),
                    },
                ],
                "temperature": 0,
                "seed": 13,
                "max_tokens": 512,
                "response_format": {"type": "json_object"},
            }
            r = session.post(url, json=payload, timeout=240)
            r.raise_for_status()
            raw = r.json()["choices"][0]["message"]["content"]
            try:
                items = parse(json.loads(raw), q["question"], config)
                valid = True
            except (ValueError, TypeError):
                items = []
                valid = False
            row = dict(
                id=q["id"],
                key=k,
                raw=raw,
                items=items,
                valid=valid,
                seconds=time.time() - t,
            )
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            invalid += int(not valid)
            progress.update(i, f"cached={reused} invalid={invalid}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("split")
    p.add_argument("--limit", type=int, default=0)
    generate(**vars(p.parse_args()))
