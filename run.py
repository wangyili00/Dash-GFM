"""Dash-GFM on Tree and Planar with On-Policy Refine Training (OPR) and Direct Endpoint Sampling (DES)."""

import argparse
import io
import pickle
import pickletools
import zipfile
from pathlib import Path

import networkx as nx
import torch

from dash_gfm import RECIPES, generate, train
from model import GraphTransformer


class GraphReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("networkx.classes.graph", "Graph"):
            return nx.Graph
        raise pickle.UnpicklingError(f"Unexpected object {module}.{name}")


def graphs(path, recipe):
    if path.suffix == ".pkl":
        with path.open("rb") as file:
            data = GraphReader(file).load()["train"]
        adj = torch.stack([torch.as_tensor(nx.to_numpy_array(g)) for g in data])
    else:
        data = torch.load(path, map_location="cpu", weights_only=True)
        adj = data if torch.is_tensor(data) else torch.stack(data)
    if adj.shape != (128, 64, 64) or not torch.equal(adj, adj.transpose(1, 2)):
        raise ValueError("Expected 128 symmetric 64 x 64 training adjacencies")
    if not ((adj == 0) | (adj == 1)).all() or adj.diagonal(dim1=1, dim2=2).any():
        raise ValueError("Expected binary adjacencies with a zero diagonal")
    if adj.sum().item() != recipe.edge_entries:
        raise ValueError("Training split does not match the selected dataset")
    return adj.long()


def read_checkpoint(path):
    # The two DeFoG releases store Python training objects after state_dict.
    # Keep only the tensor dictionary and its scalar header in a temporary
    # in-memory copy. This avoids importing the original training framework.
    if path.suffix == ".ckpt":
        with zipfile.ZipFile(path) as src:
            key = next(k for k in src.namelist() if k.endswith("/data.pkl"))
            meta = src.read(key)
            for op, arg, offset in pickletools.genops(meta):
                if op.name == "BINUNICODE" and arg == "loops":
                    header = meta[:offset] + pickle.SETITEMS + pickle.STOP
                    buffer = io.BytesIO()
                    with zipfile.ZipFile(buffer, "w") as dst:
                        for name in src.namelist():
                            dst.writestr(name, header if name == key else src.read(name))
                    buffer.seek(0)
                    path = buffer
                    break
    return torch.load(path, map_location="cpu", weights_only=True)


def weights(path, dataset, initial):
    ckpt = read_checkpoint(path)
    if ckpt.get("dataset", dataset) != dataset:
        raise ValueError("Checkpoint belongs to a different dataset")
    if initial:
        epoch = {"tree": 19999, "planar": 59999}[dataset]
    else:
        epoch = RECIPES[dataset].epochs - 1
    if "epoch" in ckpt and ckpt["epoch"] != epoch:
        raise ValueError(f"Expected checkpoint epoch index {epoch}, got {ckpt['epoch']}")
    state = ckpt.get("state_dict", ckpt)
    return {key.removeprefix("model."): value for key, value in state.items()}


def validity(samples, dataset):
    graphs = [nx.from_numpy_array(a.numpy()) for a in samples]
    if dataset == "tree":
        valid = [nx.is_tree(g) for g in graphs]
    else:
        valid = [nx.is_connected(g) and nx.check_planarity(g)[0] for g in graphs]
    scores = torch.tensor(valid, dtype=torch.float64).view(5, 40).mean(1) * 100
    print(f"Valid (%)  {scores.mean():.2f} ± {scores.std(unbiased=False):.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    actions = parser.add_subparsers(dest="action", required=True)
    fit = actions.add_parser("train")
    fit.add_argument("--data", type=Path, required=True, help="Graph pickle or raw/train.pt")
    fit.add_argument("--init", type=Path, required=True, help="DeFoG initialization checkpoint")
    sample = actions.add_parser("sample")
    sample.add_argument("--steps", type=int, choices=(15, 25), default=25)
    sample.add_argument(
        "--weights", type=Path, help="Fine-tuned checkpoint (default: runs/DATASET.pt)"
    )
    for action in (fit, sample):
        action.add_argument("dataset", choices=RECIPES)
        action.add_argument("--out", type=Path)
    args = parser.parse_args()
    recipe = RECIPES[args.dataset]
    training = args.action == "train"
    default_ckpt = Path("runs") / f"{args.dataset}.pt"
    if training:
        source = args.init
        out = args.out or default_ckpt
    else:
        if args.steps not in recipe.steps:
            parser.error("The Planar recipe uses 25 steps")
        source = args.weights or default_ckpt
        out = args.out or Path("runs") / f"{args.dataset}-{args.steps}.pt"
    if not source.is_file():
        parser.error(f"Missing checkpoint {source}")
    if training and not args.data.is_file():
        parser.error(f"Missing graph data {args.data}")
    if out.exists():
        parser.error(f"{out} already exists. Choose a new --out path")
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(recipe.seed if training else 0)
    # Match the original CPU generator at model creation and at the first
    # loader. Seven shuffled and three sequential loader probes drew 17 seeds.
    torch.empty(17, dtype=torch.long).random_()
    model = GraphTransformer()
    model.load_state_dict(weights(source, args.dataset, training), strict=True)
    model.to(args.device)
    torch.empty(1 if training else 2, dtype=torch.long).random_()
    if training:
        train(model, graphs(args.data, recipe), recipe)
        result = dict(
            dataset=args.dataset, epoch=recipe.epochs - 1, state_dict=model.cpu().state_dict()
        )
    else:
        result = generate(model, recipe.prior(), 200, args.steps, recipe.jump, recipe.temperature)
        validity(result, args.dataset)
    with out.open("xb") as file:
        torch.save(result, file)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
