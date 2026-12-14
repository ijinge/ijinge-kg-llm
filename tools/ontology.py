"""Canonicalize only unambiguous one-to-one inverse pairs."""

from pathlib import Path
from collections import defaultdict
import sys, json, hashlib

base = Path(sys.argv[1])
rev = defaultdict(set)
for l in (base / "reverse_properties").read_text("utf8").splitlines():
    a, b = l.split()
    rev[a].add(b)
    rev[b].add(a)
types = {}
for l in (base / "fb_roles").read_text("utf8").splitlines():
    if len(l.split()) != 3:
        continue
    a, r, b = l.split()
    types[r] = [a, b]
cfg = json.loads(Path("configs/freebase.json").read_text("utf8"))
prefer = {p["attr"][1:] for p in cfg["predicates"]} | {"type.object.type"}
aliases = {}
for a in sorted(rev):
    if len(rev[a]) != 1:
        continue
    b = next(iter(rev[a]))
    if len(rev[b]) != 1 or a >= b:
        continue
    if b in prefer or (a not in types and b in types and a not in prefer):
        a, b = b, a
    aliases["+" + b] = "-" + a
    aliases["-" + b] = "+" + a
meta = {
    n: hashlib.sha256((base / n).read_bytes()).hexdigest()
    for n in ["reverse_properties", "fb_roles"]
}
print(len(aliases) // 2, "inverse pairs", len(types), "types", meta)
Path("configs/ontology.json").write_text(
    json.dumps(dict(aliases=aliases, types=types, sources=meta), ensure_ascii=False),
    "utf8",
)
