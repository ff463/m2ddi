"""Run this script inside the official MoleculeSTM/GraphMVP Linux environment."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
from rdkit import Chem
from torch_geometric.loader import DataLoader

from m2ddi.preprocessing.features import MoleculeSTMGraphEncoder, file_sha256, write_feature_cache


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--drug-table", type=Path, required=True)
    parser.add_argument("--moleculestm-repo", type=Path, required=True)
    parser.add_argument("--graphmvp-checkpoint", type=Path, required=True)
    parser.add_argument("--molecule-projection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    sys.path.insert(0, str(args.moleculestm_repo))
    from MoleculeSTM.datasets.utils import mol_to_graph_data_obj_simple

    with args.drug_table.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t" if args.drug_table.suffix == ".tsv" else ","))
    graphs = []
    for row in rows:
        molecule = Chem.MolFromSmiles(row["smiles"])
        if molecule is None:
            raise ValueError(f"Invalid SMILES for {row['canonical_id']}: {row['smiles']}")
        graphs.append(mol_to_graph_data_obj_simple(molecule))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = MoleculeSTMGraphEncoder(
        args.moleculestm_repo, args.graphmvp_checkpoint, args.molecule_projection
    ).to(device)
    outputs = []
    for batch in DataLoader(graphs, batch_size=args.batch_size, shuffle=False):
        outputs.append(encoder(batch.to(device)).cpu())
    write_feature_cache(
        args.output,
        [row["canonical_id"] for row in rows],
        torch.cat(outputs),
        {
            "encoder": "GraphMVP_G via official MoleculeSTM",
            "graphmvp_sha256": file_sha256(args.graphmvp_checkpoint),
            "projection_sha256": file_sha256(args.molecule_projection),
            "num_layer": 5,
            "gnn_type": "gin",
            "pooling": "mean",
            "frozen": True,
        },
    )


if __name__ == "__main__":
    main()
