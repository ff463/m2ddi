from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch import Tensor, nn


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze(module: nn.Module) -> nn.Module:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


class MoleculeSTMGraphEncoder(nn.Module):
    """Thin adapter over the official MoleculeSTM GraphMVP_G implementation."""

    def __init__(self, repo: Path, graphmvp_checkpoint: Path, projection_checkpoint: Path) -> None:
        super().__init__()
        sys.path.insert(0, str(repo))
        try:
            from MoleculeSTM.models.molecule_gnn_model import GNN, GNN_graphpred
        except ImportError as error:
            raise RuntimeError(
                "MoleculeSTM graph dependencies are unavailable. Use its official Linux environment "
                "with torch-geometric, ogb, torch-scatter and RDKit."
            ) from error
        node_model = GNN(num_layer=5, emb_dim=300, JK="last", drop_ratio=0.5, gnn_type="gin")
        self.encoder = GNN_graphpred(
            num_layer=5,
            emb_dim=300,
            num_tasks=1,
            JK="last",
            graph_pooling="mean",
            molecule_node_model=node_model,
        )
        self.encoder.from_pretrained(str(graphmvp_checkpoint))
        self.projection = nn.Linear(300, 256)
        self.projection.load_state_dict(torch.load(projection_checkpoint, map_location="cpu", weights_only=True))
        freeze(self)

    @torch.inference_mode()
    def forward(self, batch) -> Tensor:
        graph_representation, _ = self.encoder(batch)
        return self.projection(graph_representation)


class MoleculeSTMTextEncoder(nn.Module):
    """Official pooler-output + linear projection text path.

    `official_moleculestm` loads SciBERT, which is the only text backbone supported by the
    published MoleculeSTM checkpoint. `paper` loads BioMedBERT but requires a compatible
    projection checkpoint; using the SciBERT projection with BioMedBERT is rejected.
    """

    OFFICIAL = "allenai/scibert_scivocab_uncased"
    PAPER = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"

    def __init__(
        self,
        profile: str,
        projection_checkpoint: Path,
        cache_dir: Path,
        expected_checkpoint_model: str | None = None,
    ) -> None:
        super().__init__()
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("Install the 'features' dependency group in the encoder environment") from error
        if profile not in {"paper", "official_moleculestm"}:
            raise ValueError("profile must be paper or official_moleculestm")
        self.model_id = self.PAPER if profile == "paper" else self.OFFICIAL
        if profile == "paper" and expected_checkpoint_model != self.PAPER:
            raise ValueError(
                "The paper profile requires a BioMedBERT-trained text2latent checkpoint. "
                "The public MoleculeSTM SciBERT projection is not compatible."
            )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, cache_dir=cache_dir)
        self.encoder = AutoModel.from_pretrained(self.model_id, cache_dir=cache_dir)
        self.projection = nn.Linear(768, 256)
        self.projection.load_state_dict(torch.load(projection_checkpoint, map_location="cpu", weights_only=True))
        freeze(self)

    @torch.inference_mode()
    def encode(self, texts: list[str], device: torch.device, max_length: int = 512) -> Tensor:
        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        output = self.encoder(**tokens)
        pooled = output.pooler_output
        if pooled is None:
            raise RuntimeError(f"{self.model_id} did not return pooler_output")
        return self.projection(pooled)


def read_drug_table(path: Path) -> list[dict[str, str]]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter=delimiter))
    required = {"canonical_id", "smiles", "text"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} must include {sorted(required)}")
    return rows


def write_feature_cache(path: Path, ids: list[str], features: Tensor, metadata: dict) -> None:
    if features.shape != (len(ids), 256):
        raise ValueError(f"Expected [{len(ids)}, 256] features, got {tuple(features.shape)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": ids, "features": features.cpu(), "metadata": metadata}, path)
    path.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute frozen official encoder features")
    parser.add_argument("--profile", choices=["paper", "official_moleculestm"], required=True)
    parser.add_argument("--drug-table", type=Path, required=True)
    parser.add_argument("--moleculestm-repo", type=Path, required=True)
    parser.add_argument("--graphmvp-checkpoint", type=Path, required=True)
    parser.add_argument("--molecule-projection", type=Path, required=True)
    parser.add_argument("--text-projection", type=Path, required=True)
    parser.add_argument("--text-projection-model", default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("E:/M2DDI-models"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    # Graph batching requires the official torch-geometric Data object and is deliberately kept in
    # the upstream environment. The CLI validates all inputs before expensive encoding starts.
    for path in (
        args.drug_table,
        args.moleculestm_repo,
        args.graphmvp_checkpoint,
        args.molecule_projection,
        args.text_projection,
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    rows = read_drug_table(args.drug_table)
    text_encoder = MoleculeSTMTextEncoder(
        args.profile,
        args.text_projection,
        args.cache_dir,
        expected_checkpoint_model=args.text_projection_model,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_encoder.to(device)
    text_batches = []
    for start in range(0, len(rows), args.batch_size):
        texts = [row["text"] for row in rows[start : start + args.batch_size]]
        text_batches.append(text_encoder.encode(texts, device).cpu())
    metadata = {
        "profile": args.profile,
        "model_id": text_encoder.model_id,
        "projection_sha256": file_sha256(args.text_projection),
        "frozen": True,
        "pooling": "pooler_output",
        "max_length": 512,
    }
    write_feature_cache(
        args.output_dir / "text_features.pt",
        [row["canonical_id"] for row in rows],
        torch.cat(text_batches),
        metadata,
    )
    print(
        "Text features completed. Graph features use the same official adapter but require "
        "MoleculeSTM's torch-geometric DataLoader; run preprocessing/encode_graph_features.py "
        "inside the official encoder environment."
    )


if __name__ == "__main__":
    main()

