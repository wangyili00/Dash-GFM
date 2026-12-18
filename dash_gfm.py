"""On-Policy Refine Training (OPR) and Direct Endpoint Sampling (DES) for Dash-GFM."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Recipe:
    seed: int
    epochs: int
    lr: float
    mask_range: tuple
    refine_weight: float
    jump: float
    temperature: float
    steps: tuple
    edge_entries: int  # Sum of the 128 training adjacencies (both directions).

    def prior(self):
        count = torch.tensor([128 * 64 * 63 - self.edge_entries, self.edge_entries]).float()
        return count / count.sum()


TREE = Recipe(13, 5, 5e-6, (0.0, 0.15), 0.02, 0.99, 0.90, (15, 25), 16128)
PLANAR = Recipe(0, 30, 7e-6, (0.50, 0.80), 0.05, 0.98, 1.00, (25,), 45524)
RECIPES = {"tree": TREE, "planar": PLANAR}


def symmetric(labels):
    upper = labels.triu(diagonal=1)
    return upper + upper.transpose(1, 2)


def draw(node_probs, edge_probs):
    # Drawing the single node category keeps the random sequence reproducible.
    node_probs.reshape(-1, 1).multinomial(1, replacement=True)
    labels = edge_probs.reshape(-1, 2).multinomial(1, replacement=True)
    return symmetric(labels.view(-1, 64, 64))


def posterior(logits, temperature):
    x, e = logits
    px = (x / temperature).softmax(-1)
    pe = (e / temperature).softmax(-1)
    pe = 0.5 * (pe + pe.transpose(1, 2))
    return px, pe / pe.sum(-1, keepdim=True).clamp_min(1e-8)


def graph_ce(logits, clean):
    x, e = logits
    mask = ~torch.eye(64, dtype=torch.bool, device=e.device)
    targets = torch.zeros_like(clean[:, :, 0])
    node_loss = F.cross_entropy(x.reshape(-1, 1), targets.flatten())
    edge_loss = F.cross_entropy(e[:, mask].reshape(-1, 2), clean[:, mask].flatten())
    return node_loss + 5 * edge_loss


def opr_loss(model, clean, recipe, prior):
    """One base prediction, one detached proposal, one same-time correction."""
    low, high = recipe.mask_range
    mask = low + (high - low) * torch.rand(len(clean), 1, device=clean.device)
    t = 1 - mask
    tau = t[:, None, None]
    pe = tau * F.one_hot(clean, 2).float() + (1 - tau) * prior
    pe.diagonal(dim1=1, dim2=2).fill_(0.5)
    noisy = F.one_hot(draw(pe.new_ones(len(clean), 64, 1), pe), 2).float()
    base = graph_ce(model(noisy, t), clean)

    with torch.no_grad():
        model.eval()
        _, probs = posterior(model(noisy, t), 1.0)
        proposal = F.one_hot(symmetric(probs.argmax(-1)), 2).float()
        model.train()
    refine = graph_ce(model(proposal, t), clean)
    return base + recipe.refine_weight * refine


@torch.no_grad()
def endpoint_batch(model, prior, batch, steps, jump, temperature):
    """One full graph draw per model call, including the terminal step."""
    device = next(model.parameters()).device
    # Drawing the fixed node count of 64 advances the CPU random stream.
    counts = torch.zeros(65)
    counts[64] = 1
    torch.distributions.Categorical(counts).sample((batch,))
    initial = draw(prior.new_ones(batch, 64, 1), prior.expand(batch, 64, 64, 2))
    edges = F.one_hot(initial.to(device), 2).float()
    # Only the initial state has [0, 0] on its diagonal. Later draws encode no edge.
    edges.diagonal(dim1=1, dim2=2).zero_()
    for i in range(steps):
        t = torch.full((batch, 1), float(i), device=device) / steps
        if i:
            t = jump + (1 - jump) * t
        px, pe = posterior(model(edges, t), temperature)
        pe.diagonal(dim1=1, dim2=2).fill_(0.5)
        adjacency = draw(px, pe)
        edges = F.one_hot(adjacency, 2).float()
    return adjacency.byte().cpu()


@torch.no_grad()
def generate(model, prior, count, steps, jump, temperature):
    model.eval()
    batches = []
    for start in range(0, count, 16):
        batches.append(
            endpoint_batch(model, prior, min(count - start, 16), steps, jump, temperature)
        )
    return torch.cat(batches)


def train(model, graphs, recipe):
    device = next(model.parameters()).device
    prior = recipe.prior().to(device)
    loader = torch.utils.data.DataLoader(graphs, batch_size=8, shuffle=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=recipe.lr, amsgrad=True, weight_decay=1e-12
    )
    for epoch in range(1, recipe.epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for clean in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = opr_loss(model, clean.to(device), recipe, prior)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.detach()
        print(f"Epoch {epoch}/{recipe.epochs}  loss {total.item() / len(loader):.6f}", flush=True)

        # These interim validation draws affect later training RNG. The terminal
        # validation has no effect on the selected weights and can be omitted.
        if recipe == PLANAR and epoch in (10, 20):
            torch.empty(2 if epoch == 10 else 1, dtype=torch.long).random_()
            generate(model, prior, 40, 15, 0.96, 1.0)
