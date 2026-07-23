from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .baselines import build_model
from .model import M2DDIConfig
from .train import TensorTreeDataset


def mask_drug_modalities(batch: dict, drug_ids: torch.Tensor, selected: set[int], modality: str) -> None:
    selected_tensor = torch.tensor(sorted(selected), device=drug_ids.device)
    mask = torch.isin(drug_ids, selected_tensor) if selected else torch.zeros_like(drug_ids, dtype=torch.bool)
    if modality in {"structural", "functional"}:
        key = f"{modality}_pair"
        half = batch[key].shape[1] // 2
        batch[key][:, :half] *= (~mask[:, 0]).unsqueeze(-1)
        batch[key][:, half:] *= (~mask[:, 1]).unsqueeze(-1)
    elif modality == "atc":
        batch["atc_codes"][mask] = -1
    elif modality == "relational":
        batch["graph"]["endpoint_features"] *= (~mask).unsqueeze(-1)
        unavailable_pair = mask.any(dim=1)
        batch["graph"]["edge_mask"][unavailable_pair] = 0
    else:
        raise ValueError(modality)


def macro_f1_multiclass(prediction: np.ndarray, target: np.ndarray, labels: int) -> float:
    values = []
    for label in range(labels):
        tp = np.sum((prediction == label) & (target == label))
        fp = np.sum((prediction == label) & (target != label))
        fn = np.sum((prediction != label) & (target == label))
        values.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(values))


def metrics(logits: torch.Tensor, labels: torch.Tensor, task: str) -> dict[str, float]:
    if task == "multiclass":
        prediction = logits.argmax(dim=-1).numpy()
        target = labels.numpy()
        accuracy = float(np.mean(prediction == target))
        observed = accuracy
        pred_hist = np.bincount(prediction, minlength=logits.shape[1]) / len(target)
        true_hist = np.bincount(target, minlength=logits.shape[1]) / len(target)
        expected = float(np.sum(pred_hist * true_hist))
        kappa = (observed - expected) / (1 - expected) if expected < 1 else 0.0
        return {
            "accuracy": accuracy,
            "macro_f1": macro_f1_multiclass(prediction, target, logits.shape[1]),
            "cohen_kappa": kappa,
        }
    prediction = torch.sigmoid(logits).ge(0.5).numpy()
    target = labels.numpy().astype(bool)
    tp = np.logical_and(prediction, target).sum(axis=0)
    fp = np.logical_and(prediction, ~target).sum(axis=0)
    fn = np.logical_and(~prediction, target).sum(axis=0)
    per_label = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) != 0)
    micro = 2 * tp.sum() / max(1, 2 * tp.sum() + fp.sum() + fn.sum())
    result = {"micro_f1": float(micro), "macro_f1": float(per_label.mean())}
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        probabilities = torch.sigmoid(logits).numpy()
        result["micro_auprc"] = float(average_precision_score(target, probabilities, average="micro"))
        result["micro_auroc"] = float(roc_auc_score(target, probabilities, average="micro"))
    except (ImportError, ValueError):
        pass
    return result


@torch.inference_mode()
def evaluate(
    model,
    loader,
    task: str,
    device: torch.device,
    missing_modality: str | None = None,
    missing_rate: float = 0.0,
    seed: int = 0,
) -> dict[str, float]:
    model.eval()
    all_drugs = sorted({int(x) for batch in loader for x in batch["drug_ids"].flatten()})
    rng = random.Random(seed)
    selected = set(rng.sample(all_drugs, round(len(all_drugs) * missing_rate)))
    logits, labels = [], []
    for batch in loader:
        target = batch.pop("labels")
        drug_ids = batch.pop("drug_ids")
        if missing_modality:
            mask_drug_modalities(batch, drug_ids, selected, missing_modality)

        def move(value):
            return {key: move(item) for key, item in value.items()} if isinstance(value, dict) else value.to(device)

        result = model(**move(batch), update_balance=False)
        logits.append(result["logits"].cpu())
        labels.append(target)
    return metrics(torch.cat(logits), torch.cat(labels), task)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--robustness", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    raw = checkpoint["config"]
    cfg = M2DDIConfig(**raw["model"], num_labels=raw["num_labels"])
    model = build_model(checkpoint["model_name"], cfg)
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    test = TensorTreeDataset(torch.load(args.data_dir / "test.pt", map_location="cpu", weights_only=True))
    loader = DataLoader(test, batch_size=args.batch_size)
    result = {"complete": evaluate(model, loader, raw["task"], device)}
    if args.robustness:
        for modality in ("structural", "functional", "relational", "atc"):
            result[modality] = {
                str(rate): evaluate(model, loader, raw["task"], device, modality, rate, args.seed)
                for rate in (0.1, 0.3, 0.5, 0.7, 0.9)
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
