from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from .baselines import build_model
from .model import M2DDIConfig, ddi_loss


class TensorTreeDataset(Dataset):
    """Slices the tensor tree stored in a processed split file."""

    def __init__(self, tree: dict) -> None:
        self.tree = tree
        self.length = int(tree["labels"].shape[0])

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict:
        def take(value):
            return {key: take(item) for key, item in value.items()} if isinstance(value, dict) else value[index]

        return take(self.tree)


def load_config(path: Path) -> tuple[M2DDIConfig, dict]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return M2DDIConfig(**raw["model"], num_labels=raw["num_labels"]), raw


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, optimizer, task, device, train: bool) -> tuple[float, float]:
    model.train(train)
    total_loss = total_correct = total_examples = 0
    for batch in loader:
        labels = batch.pop("labels").to(device)
        batch.pop("drug_ids", None)

        def move(value):
            return {key: move(item) for key, item in value.items()} if isinstance(value, dict) else value.to(device)

        batch = move(batch)
        with torch.set_grad_enabled(train):
            result = model(**batch, update_balance=train)
            loss = ddi_loss(result["logits"], labels, task)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        size = labels.shape[0]
        total_loss += loss.item() * size
        if task == "multiclass":
            total_correct += (result["logits"].argmax(-1) == labels).sum().item()
        total_examples += size
    accuracy = total_correct / total_examples if task == "multiclass" else float("nan")
    return total_loss / total_examples, accuracy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/run.pt"))
    parser.add_argument(
        "--model",
        choices=["m2ddi", "static_fusion", "ensemble", "structural", "functional", "relational"],
        default="m2ddi",
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    cfg, raw = load_config(args.config)
    seed_everything(args.seed if args.seed is not None else raw["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = TensorTreeDataset(torch.load(args.data_dir / "train.pt", map_location="cpu", weights_only=True))
    valid_set = TensorTreeDataset(torch.load(args.data_dir / "valid.pt", map_location="cpu", weights_only=True))
    train_cfg = raw["training"]
    train_loader = DataLoader(train_set, batch_size=train_cfg["batch_size"], shuffle=True)
    valid_loader = DataLoader(valid_set, batch_size=train_cfg["batch_size"])
    model = build_model(args.model, cfg).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"]
    )
    best = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, train_cfg["epochs"] + 1):
        train_loss, train_acc = run_epoch(model, train_loader, optimizer, raw["task"], device, True)
        valid_loss, valid_acc = run_epoch(model, valid_loader, optimizer, raw["task"], device, False)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} valid_loss={valid_loss:.4f} "
            f"train_acc={train_acc:.4f} valid_acc={valid_acc:.4f}"
        )
        if valid_loss < best:
            best = valid_loss
            torch.save(
                {"model": model.state_dict(), "config": raw, "epoch": epoch, "model_name": args.model},
                args.output,
            )


if __name__ == "__main__":
    main()
