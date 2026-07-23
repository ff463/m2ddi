from __future__ import annotations

import argparse
from pathlib import Path

import torch

from m2ddi.model import M2DDIConfig
from m2ddi.smoke import synthetic_batch


def make_split(cfg: M2DDIConfig, size: int, offset: int) -> dict:
    result = synthetic_batch(cfg, size)
    result["drug_ids"] = torch.stack(
        [torch.arange(offset, offset + size), torch.arange(offset + 1, offset + size + 1)], dim=1
    )
    result["labels"] = torch.randint(cfg.num_labels, (size,))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    cfg = M2DDIConfig(num_labels=8, num_atc_tokens=64, dropout=0.0)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(make_split(cfg, 12, 0), args.output / "train.pt")
    torch.save(make_split(cfg, 6, 20), args.output / "valid.pt")
    torch.save(make_split(cfg, 6, 30), args.output / "test.pt")


if __name__ == "__main__":
    main()
