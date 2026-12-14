"""Only train-time functions accept answers. All traversals use signed relations."""

from collections import defaultdict, deque
import operator


class Budget(Exception):
    pass


class Graph:
    def __init__(self, triples, schema):
        self.adj = defaultdict(lambda: defaultdict(set))
        self.schema = schema
        for a, r, b in triples:
            for s, d, t in [(a, "+" + r, b), (b, "-" + r, a)]:
                self.adj[s][schema.get("aliases", {}).get(d, d)].add(t)

    def relations(self, rows):
        return sorted({r for b in rows for r in self.adj.get(b[-1], {})})

    def step(self, rows, r, budget=None):
        out = set()
        for b in rows:
            ends = self.adj.get(b[-1], {}).get(r, ())
            if budget is not None:
                budget[0] -= len(ends)
                if budget[0] < 0:
                    raise Budget()
            out.update(b + (v,) for v in ends)
        return out

    def replay(self, s, path, budget=None):
        rows = {(s,)}
        for r in path:
            rows = self.step(rows, r, budget)
        return rows

    def distances(self, a, h):
        # Every input triple has both traversal directions.
        d = {a: 0}
        q = deque([a])
        while q:
            v = q.popleft()
            if d[v] >= h:
                continue
            for ends in self.adj.get(v, {}).values():
                for w in ends:
                    if w not in d:
                        d[w] = d[v] + 1
                        q.append(w)
        return d

    def enumerate(self, s, a, d, limit, cap):
        found = set()

        def visit(v, path, seen, remaining):
            nonlocal cap
            if v == a:
                if not remaining:
                    found.add(path)
                return
            if not remaining:
                return
            for r, ends in sorted(self.adj.get(v, {}).items()):
                for w in sorted(ends):
                    cap -= 1
                    if cap < 0:
                        raise Budget()
                    if w not in seen and d.get(w, limit + 1) < remaining:
                        visit(w, path + (r,), seen | {w}, remaining - 1)

        for depth in range(d[s], limit + 1):
            visit(s, (), {s}, depth)
        return sorted(found, key=lambda p: (len(p), p))

    def groups(self, seeds, answers, H, extra, cap):
        for a in sorted(answers):
            d = self.distances(a, H)
            for s in sorted(seeds):
                out = {}
                reason = "ok"
                if s not in d:
                    reason = "unreachable"
                else:
                    try:
                        paths = self.enumerate(s, a, d, min(H, d[s] + extra), cap)
                        budget = [cap]
                        for path in paths:
                            ends = {b[-1] for b in self.replay(s, path, budget)}
                            if not ends or a not in ends:
                                raise RuntimeError("execution mismatch")
                            out[path] = len(ends & answers) / len(ends)
                    except Budget:
                        reason = "truncated"
                        out = {}
                yield s, a, reason, out

    def eval(self, b, p):
        # Bind to the latest entity of the specified type, or the current node.
        role = p.get("role", "current")
        if role == "candidate" and len(b) < 2:
            return None
        if role in ("current", "candidate"):
            v = b[-1]
        elif role == "seed":
            v = b[0]
        else:
            ids = [
                i
                for i, v in enumerate(b)
                if role in self.adj.get(v, {}).get("+type.object.type", ())
            ]
            if not ids:
                return None
            v = b[ids[-1]]
        attr = self.schema.get("aliases", {}).get(p["attr"], p["attr"])
        values = self.adj.get(v, {}).get(attr, ())
        if not values:
            return None
        op = p["op"]
        val = p["value"]
        if op == "year":
            import re

            years = [x[:4] for x in values if re.match(r"^[0-9]{4}(?:-|$)", x)]
            return val in years if years else None
        if op in ["eq", "ne"]:
            present = any(x.casefold() == val.casefold() for x in values)
            return present if op == "eq" else not present
        try:
            return any(
                {
                    "lt": operator.lt,
                    "gt": operator.gt,
                    "ge": operator.ge,
                    "le": operator.le,
                }[op](float(x), float(val))
                for x in sorted(values)
            )
        except (ValueError, TypeError):
            return None

    def features(self, rows, items, feedback=True):
        active = []
        counts = [0, 0, 0]
        for b in sorted(rows):
            mask = [True] * len(items)
            vals = []
            if feedback:
                for j, item in enumerate(items):
                    p = item.get("predicate")
                    if not p:
                        continue
                    v = self.eval(b, p)
                    vals.append(v)
                    if p.get("once") and item["kind"] != "exclude" and v is True:
                        mask[j] = False
            if vals:
                counts[1 if False in vals else 0 if all(vals) else 2] += 1
            active.append(mask)
        return active, [n / max(1, len(rows)) for n in counts]


def labels(paths, partial=True):
    prefix = ()
    while paths:
        nxt = {p[len(prefix)] if len(p) > len(prefix) else None for p in paths}
        if None in nxt:
            if len(nxt) == 1:
                yield prefix, 1, None
            break
        if len(nxt) > 1:
            if partial:
                yield prefix, 0, None
            break
        r = next(iter(nxt))
        yield prefix, 0, r
        prefix += (r,)


def targets(groups, arm, tx, ty):
    for s, a, reason, paths in groups:
        if reason != "ok":
            continue
        keep = [tuple(p) for p, x, y in paths if arm in "AC" or (x >= tx and y >= ty)]
        if not keep:
            continue
        if arm in "ACV":
            for p in keep:
                for u, z, r in labels([p]):
                    yield s, u, z, r, 1 / len(keep)
        else:
            for u, z, r in labels(keep, arm != "U"):
                yield s, u, z, r, 1.0
