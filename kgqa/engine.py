import math, torch
from .model import loss_term
from .graph import targets, structural
from .encoder import reltext
from collections import defaultdict


def rel(r):
    return "passage: " + reltext(r)


class State:
    def __init__(self, model, enc, q, items, arm, fixed_gate=None):
        self.m = model
        self.enc = enc
        self.arm = arm
        self.fixed = fixed_gate
        self.q = enc.vec("query: " + q)
        self.items = [] if arm in "ABE" else items
        self.v = enc.stack(["query: " + i["text"] for i in self.items])
        self.sign = self.q.new_tensor(
            [-1 if i["kind"] == "exclude" else 1 for i in self.items]
        )
        self.hidden = {}

    def h(self, s, u):
        if (s, u) not in self.hidden:
            self.hidden[s, u] = (
                self.m.gru(self.enc.vec(rel(u[-1])), self.h(s, u[:-1]))
                if u
                else self.m.start(self.q, self.enc.vec("passage: " + s))
            )
        return self.hidden[s, u]

    def step(self, s, u, rels, masks, rho, weights=None, neighborhood=None):
        if self.arm in "ABSEF":
            masks = [[True] * len(self.items)]
            rho = [0.0, 0.0, 0.0]
            weights = None
        return self.m(
            self.q,
            self.h(s, u),
            self.enc.stack([rel(r) for r in rels]),
            self.v,
            self.sign,
            self.q.new_tensor(masks, dtype=torch.bool),
            self.q.new_tensor(rho),
            self.fixed,
            weights,
            neighborhood,
        )


def train_loss(net, enc, z, cfg, tx, ty):
    items = z["items"]
    if cfg.mask and torch.rand(()).item() < cfg.mask:
        items = []
    state = State(net, enc, z["question"], items, cfg.arm, cfg.fixed_gate)
    labels = defaultdict(list)
    for s, u, end, r, w in targets(z["groups"], cfg.arm, tx, ty, cfg.method):
        labels[s, u].append((end, r, w))
    terms = []
    for idx, (s, path, rels, counts, rho) in enumerate(z["states"]):
        u = tuple(path)
        if (s, u) not in labels:
            continue
        masks, weights = zip(*counts)
        if not items:
            masks = [[]]
            rho = [0.0, 0.0, 0.0]
            weights = None
        neighborhood = z["structure"][idx] if structural(cfg) else None
        delta, pi, g = state.step(s, u, rels, masks, rho, weights, neighborhood)
        for end, r, w in labels[s, u]:
            terms.append(w * loss_term(delta, pi, end, rels.index(r) if r else None))
    if not terms:
        return None
    return torch.stack(terms).sum() / (len(z["groups"]) * (cfg.H + 1))


@torch.no_grad()
def search(net, enc, g, question, seeds, items, cfg):
    st = State(net, enc, question, items, cfg.arm, cfg.fixed_gate)
    beam = [(0.0, s, (), {(s,)}) for s in seeds]
    final = []
    for depth in range(cfg.H + 1):
        future = []
        for score, s, u, rows in beam:
            rs = g.relations(rows)
            masks, rho = g.features(rows, st.items, cfg.arm not in "ABSEF")
            neighborhood = g.neighborhood(rows, rs) if structural(cfg) else None
            logit, pi, gate = st.step(s, u, rs, masks, rho, neighborhood=neighborhood)
            logend = torch.nn.functional.logsigmoid(logit).item() if rs else 0.0
            final.append(
                dict(
                    seed=s,
                    prefix=u,
                    score=(score + logend) / (depth + 1),
                    entities=sorted({b[-1] for b in rows}),
                    forced="dead" if not rs else "limit" if depth == cfg.H else "none",
                )
            )
            if depth == cfg.H or not rs:
                continue
            go = score + torch.nn.functional.logsigmoid(-logit).item()
            for r, p in zip(rs, pi.tolist()):
                future.append((go + math.log(max(1e-30, p)), s, u + (r,), rows))
        beam = []
        for sc, s, u, prev in sorted(future, key=lambda t: (-t[0], t[1], t[2]))[
            : cfg.beam
        ]:
            # Abort the run rather than silently returning a truncated entity set.
            beam.append((sc, s, u, g.step(prev, u[-1], [cfg.online_cap])))
        if not beam:
            break
    return sorted(final, key=lambda z: (-z["score"], z["seed"], z["prefix"]))[: cfg.k]
