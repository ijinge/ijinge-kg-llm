"""Relation and stop heads with optional neighborhood feedback."""

import torch
from torch import nn
from torch.nn import functional as F


class Reasoner(nn.Module):
    def __init__(self, dim, hidden=256, structure=False):
        super().__init__()
        self.init = nn.Linear(2 * dim, hidden)
        self.gru = nn.GRUCell(dim, hidden)
        self.base = nn.Linear(dim + hidden, dim, bias=False)
        self.match = nn.Linear(dim, dim, bias=False)
        self.context = nn.Linear(dim + hidden, hidden)
        self.item = nn.Linear(dim, hidden, bias=False)
        self.att = nn.Linear(hidden, 1, bias=False)
        self.gate = nn.Linear(2 * dim + hidden, 1)
        self.end = nn.Linear(dim + hidden + 3, 1)
        if structure:
            # Fixed initial values keep the shared backbone identical across arms.
            self.edge_bias = nn.Parameter(torch.tensor([0.0, 1.0, 0.0]))
            self.stop_bias = nn.Parameter(torch.zeros(2))
            self.view_scale = nn.Parameter(torch.tensor(1.0))

    def start(self, q, seed):
        return torch.tanh(self.init(torch.cat((q, seed))))

    def forward(
        self,
        q,
        h,
        rels,
        views,
        signs,
        mask,
        rho,
        fixed_gate=None,
        weights=None,
        neighborhood=None,
    ):
        state = torch.cat((q, h))
        end = self.end(torch.cat((state, rho))).squeeze(-1)
        bias = 0.0
        if neighborhood is not None:
            local, summary = neighborhood
            evidence = q.new_tensor(local).reshape(-1, 3)
            bias = evidence @ self.edge_bias
            end = end + q.new_tensor(summary) @ self.stop_bias
        base = F.softmax(rels @ self.base(state) + bias, dim=0)
        g = state.new_zeros(())
        if not len(views) or not len(mask):
            return end, base, g
        # Empty rows contribute zero, even when other bindings still have active views.
        a = self.att(torch.tanh(self.context(state) + self.item(views))).flatten()
        if neighborhood is not None and len(rels):
            # E5 vectors are normalized. Accessibility reweights attention, it
            # never marks a predicate satisfied or removes a legal relation.
            useful = evidence[:, 0] * evidence[:, 1]
            similarity = (views @ rels.T).clamp_min(0)
            a = a + self.view_scale * (similarity * useful).amax(dim=1)
        masked = a.expand_as(mask).masked_fill(~mask, -1e9)
        att = torch.softmax(masked, dim=1) * mask
        w = q.new_ones(len(mask)) if weights is None else q.new_tensor(weights)
        alpha = (w @ att) / w.sum()
        v = alpha @ views
        g = (
            torch.sigmoid(self.gate(torch.cat((state, v)))).squeeze()
            if fixed_gate is None
            else state.new_tensor(fixed_gate)
        )
        g = g * mask.any().float()
        aux = F.softmax(rels @ self.match((alpha * signs) @ views) + bias, dim=0)
        return end, (1 - g) * base + g * aux, g


def loss_term(end, pi, label, index):
    z = F.binary_cross_entropy_with_logits(end, end.new_tensor(float(label)))
    if index is not None:
        z = z - pi[index].clamp_min(1e-30).log()
    return z
