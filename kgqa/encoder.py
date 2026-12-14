"""Disk-backed frozen encoder. The diagnostic hashing mode is NEVER a paper result."""

import hashlib, sqlite3, re
from functools import lru_cache
import torch
import numpy as np


def reltext(r):
    return ("forward " if r.startswith("+") else "inverse ") + r[1:].replace(
        "_", " "
    ).replace(".", " / ")


def pathtext(path, types):
    def step(r):
        if r[1:] not in types:
            return reltext(r)
        a, b = types[r[1:]]
        if r[0] == "-":
            a, b = b, a
        return a + " " + reltext(r) + " " + b

    return " -> ".join(map(step, path)) or "identity"


class Encoder:
    def __init__(self, kind, device):
        self.kind = kind
        self.device = device
        self.model = None
        self.dim = 768 if kind == "e5" else 128
        self.db = sqlite3.connect(
            "data/" + kind + "-" + device + "-v2.sqlite", timeout=90
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS emb (text TEXT PRIMARY KEY, v BLOB NOT NULL)"
        )

    def encode(self, ts):
        if self.kind == "hash":
            out = np.zeros((len(ts), self.dim), np.float32)
            for i, text in enumerate(ts):
                for w in re.findall(r"\w+", text.lower()):
                    h = hashlib.sha256(w.encode()).digest()
                    out[i, h[0] % self.dim] += 1 if h[1] % 2 else -1
            return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        if self.model is None:
            from transformers import AutoTokenizer, AutoModel

            self.tokenizer = AutoTokenizer.from_pretrained(
                "models/e5", local_files_only=True
            )
            self.model = (
                AutoModel.from_pretrained("models/e5", local_files_only=True)
                .eval()
                .to(self.device)
            )
            if self.device == "cuda":
                self.model.half()
        x = self.tokenizer(
            ts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            z = self.model(**x).last_hidden_state.float()
            m = x.attention_mask.unsqueeze(-1)
            return (
                torch.nn.functional.normalize((z * m).sum(1) / m.sum(1), dim=1)
                .cpu()
                .numpy()
            )

    def ensure(self, texts):
        texts = list(dict.fromkeys(texts))
        missing = []
        for i in range(0, len(texts), 400):
            part = texts[i : i + 400]
            hit = {
                x[0]
                for x in self.db.execute(
                    "select text from emb where text in ("
                    + ",".join("?" * len(part))
                    + ")",
                    part,
                )
            }
            missing.extend(t for t in part if t not in hit)
        for i in range(0, len(missing), 48):
            batch = missing[i : i + 48]
            vectors = self.encode(batch)
            with self.db:
                self.db.executemany(
                    "insert or ignore into emb values(?,?)",
                    [(t, v.tobytes()) for t, v in zip(batch, vectors)],
                )

    @lru_cache(12000)
    def vec(self, t):
        row = self.db.execute("select v from emb where text=?", (t,)).fetchone()
        if row is None:
            raise ValueError("missing encoded text: " + t[:80])
        return torch.from_numpy(np.frombuffer(row[0], dtype=np.float32).copy()).to(
            self.device
        )

    def stack(self, ts):
        return (
            torch.stack([self.vec(t) for t in ts])
            if ts
            else torch.empty(0, self.dim, device=self.device)
        )
