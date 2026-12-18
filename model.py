"""Graph Transformer adapted from DeFoG for 64-node graphs."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def diagonal(a):
    return a.diagonal(dim1=-2, dim2=-1)


def cycle_features(a):
    """Keep the original global 3/4/5/6-cycle formulas and scaling."""
    d = a.sum(-1)
    a2 = a @ a
    a3 = a2 @ a
    a4 = a3 @ a
    a5 = a4 @ a
    a6 = a5 @ a
    tri = diagonal(a3)
    c3 = tri.sum(-1) / 6
    c4 = (diagonal(a4) - d * (d - 1) - (a @ d.unsqueeze(-1)).squeeze(-1)).sum(-1) / 8
    c5 = (diagonal(a5) - 2 * tri * d - (a @ tri.unsqueeze(-1)).squeeze(-1) + tri).sum(-1) / 10
    c6 = (
        diagonal(a6).sum(-1)
        - 3 * diagonal(a3**2).sum(-1)
        + 9 * (a * a2.pow(2)).sum((-2, -1))
        - 6 * (diagonal(a2) * diagonal(a4)).sum(-1)
        + 6 * diagonal(a4).sum(-1)
        - 4 * tri.sum(-1)
        + 4 * diagonal(a2).pow(3).sum(-1)
        + 3 * a3.sum((-2, -1))
        - 12 * diagonal(a2).pow(2).sum(-1)
        + 4 * diagonal(a2).sum(-1)
    ) / 12
    return (torch.stack((c3, c4, c5, c6), -1) / 10).clamp_max(1)


def features(edges, t):
    a = edges[..., 1:].sum(-1).float()
    batch, n, _ = a.shape
    degree = a.sum(-1)
    p = torch.diag_embed((1 / degree).masked_fill(degree == 0, 0)) @ a
    walk = [torch.eye(n, device=a.device).repeat(batch, 1, 1)]
    for _ in range(11):
        walk.append(walk[-1] @ p)
    rrwp = torch.stack(walk, -1)
    node = torch.cat((a.new_ones(batch, n, 1), rrwp.diagonal(dim1=1, dim2=2).transpose(1, 2)), -1)
    edge = torch.cat((edges, rrwp), -1)
    # All graphs have 64 nodes, so n / max_nodes = 1.
    freq = torch.exp(-math.log(10000) * torch.arange(32, dtype=torch.float32) / 32)
    phase = t * freq.to(t.device)
    graph = torch.cat((torch.ones_like(t), cycle_features(a), t, phase.cos(), phase.sin()), -1)
    return node, edge, graph


class GlobalPool(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lin = nn.Linear(4 * width, 64)

    def forward(self, x):
        dims = tuple(range(1, x.ndim - 1))
        # Keep reduction order for the gradients of the pooled features.
        mean = x.mean(dims)
        lo = hi = x
        for dim in reversed(dims):
            lo = lo.min(dim).values
        for dim in reversed(dims):
            hi = hi.max(dim).values
        return self.lin(torch.cat((mean, lo, hi, x.std(dims)), -1))


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(256, 256)
        self.k = nn.Linear(256, 256)
        self.v = nn.Linear(256, 256)
        self.e_add = nn.Linear(64, 256)
        self.e_mul = nn.Linear(64, 256)
        self.y_e_mul = nn.Linear(64, 256)
        self.y_e_add = nn.Linear(64, 256)
        self.y_x_mul = nn.Linear(64, 256)
        self.y_x_add = nn.Linear(64, 256)
        self.y_y = nn.Linear(64, 64)
        self.x_y = GlobalPool(256)
        self.e_y = GlobalPool(64)
        self.x_out = nn.Linear(256, 256)
        self.e_out = nn.Linear(256, 64)
        self.y_out = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64))

    def forward(self, x, e, y):
        # Normalize over neighbors separately for each channel within a head.
        q = self.q(x).unflatten(-1, (8, 32))
        k = self.k(x).unflatten(-1, (8, 32))
        score = q.unsqueeze(2) * k.unsqueeze(1) / math.sqrt(32)
        scale = self.e_mul(e).unflatten(-1, (8, 32))
        shift = self.e_add(e).unflatten(-1, (8, 32))
        score = score * (scale + 1) + shift
        edge = self.y_e_add(y).unsqueeze(1).unsqueeze(1) + (
            self.y_e_mul(y).unsqueeze(1).unsqueeze(1) + 1
        ) * score.flatten(3)
        edge = self.e_out(edge)
        attn = score.softmax(2)
        value = self.v(x).unflatten(-1, (8, 32))
        message = (attn * value.unsqueeze(1)).sum(2).flatten(2)
        node = self.y_x_add(y).unsqueeze(1) + (self.y_x_mul(y).unsqueeze(1) + 1) * message
        node = self.x_out(node)
        graph, from_e, from_x = self.y_y(y), self.e_y(e), self.x_y(x)
        graph = self.y_out(graph + from_x + from_e)
        return node, edge, graph


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()
        # The released weights use an actual global FFN width of 2048.
        self.linX1, self.linX2 = nn.Linear(256, 256), nn.Linear(256, 256)
        self.normX1, self.normX2 = nn.LayerNorm(256), nn.LayerNorm(256)
        self.linE1, self.linE2 = nn.Linear(64, 64), nn.Linear(64, 64)
        self.normE1, self.normE2 = nn.LayerNorm(64), nn.LayerNorm(64)
        self.lin_y1, self.lin_y2 = nn.Linear(64, 2048), nn.Linear(2048, 64)
        self.norm_y1, self.norm_y2 = nn.LayerNorm(64), nn.LayerNorm(64)
        self.drop = nn.Dropout(0.1)

    def forward(self, x, e, y):
        dx, de, dy = self.self_attn(x, e, y)
        x = self.normX1(x + self.drop(dx))
        e = self.normE1(e + self.drop(de))
        y = self.norm_y1(y + self.drop(dy))
        x = self.normX2(x + self.drop(self.linX2(self.drop(F.relu(self.linX1(x))))))
        e = self.normE2(e + self.drop(self.linE2(self.drop(F.relu(self.linE1(e))))))
        y = self.norm_y2(y + self.drop(self.lin_y2(self.drop(F.relu(self.lin_y1(y))))))
        return x, e, y


def mlp(width, hidden, out, activate=False):
    layers = [nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, out)]
    return nn.Sequential(*layers, *([nn.ReLU()] if activate else []))


class GraphTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp_in_X = mlp(13, 128, 256, True)
        self.mlp_in_E = mlp(14, 64, 64, True)
        self.mlp_in_y = mlp(70, 128, 64, True)
        self.tf_layers = nn.ModuleList(Layer() for _ in range(10))
        self.mlp_out_X = mlp(256, 128, 1)
        self.mlp_out_E = mlp(64, 64, 2)
        self.mlp_out_y = mlp(64, 128, 0)  # Retain empty head for strict checkpoint loading.

    def forward(self, edges, t):
        x, e, y = features(edges, t)
        e = self.mlp_in_E(e)
        e = (e + e.transpose(1, 2)) / 2
        x, y = self.mlp_in_X(x), self.mlp_in_y(y)
        for layer in self.tf_layers:
            x, e, y = layer(x, e, y)
        logits = self.mlp_out_E(e) + edges
        logits = logits * (~torch.eye(64, device=e.device, dtype=torch.bool))[..., None]
        return self.mlp_out_X(x) + 1, (logits + logits.transpose(1, 2)) / 2
