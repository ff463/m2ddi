from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

import torch

from m2ddi.data.atc import ATCVocabulary
from m2ddi.data.emergnn import EmerGNNRelease, sha256
from m2ddi.data.id_map import build_unified_id_map, read_identity_table, write_unified_id_map
from m2ddi.data.kg import KnowledgeGraph


def load_feature_cache(path: Path) -> tuple[dict[str, torch.Tensor], dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    ids, features = payload["ids"], payload["features"]
    if features.shape != (len(ids), 256):
        raise ValueError(f"Invalid feature cache shape in {path}: {tuple(features.shape)}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate IDs in {path}")
    return dict(zip(ids, features)), payload.get("metadata", {})


def load_atc(path: Path) -> dict[str, list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle, delimiter="\t" if path.suffix == ".tsv" else ",")
        if rows.fieldnames is None or not {"canonical_id", "atc_codes"}.issubset(rows.fieldnames):
            raise ValueError("ATC table requires canonical_id and atc_codes columns")
        return {
            row["canonical_id"].strip(): [x.strip() for x in row["atc_codes"].split(";") if x.strip()]
            for row in rows
        }


def load_morgan(path: Path, dataset: str) -> dict[int, torch.Tensor]:
    with path.open("rb") as handle:
        payload = pickle.load(handle, encoding="utf-8")
    if dataset == "drugbank":
        values = payload["Morgan_Features"]
        result = {index: torch.as_tensor(value, dtype=torch.float32) for index, value in enumerate(values)}
    else:
        result = {
            int(key): torch.as_tensor(value["Morgan"], dtype=torch.float32)
            for key, value in payload.items()
        }
    invalid = [key for key, value in result.items() if value.numel() != 1024]
    if invalid:
        raise ValueError(f"Morgan fingerprints must be 1024-d; invalid IDs: {invalid[:10]}")
    return result


def cumulative_kg(release: EmerGNNRelease, split: str) -> list[tuple[int, int, int]]:
    order = ("train", "valid", "test")
    last = order.index(split)
    return [triple for name in order[: last + 1] for triple in release.read_kg(name)]


def pad_subgraphs(subgraphs, max_edges: int | None = None):
    max_edges = max_edges or max((len(graph.edges) for graph in subgraphs), default=1)
    edge_index = torch.zeros(len(subgraphs), 2, max_edges, dtype=torch.long)
    edge_type = torch.zeros(len(subgraphs), max_edges, dtype=torch.long)
    edge_mask = torch.zeros(len(subgraphs), max_edges)
    source = torch.empty(len(subgraphs), dtype=torch.long)
    target = torch.empty(len(subgraphs), dtype=torch.long)
    truncated = 0
    for row, graph in enumerate(subgraphs):
        edges = graph.edges[:max_edges]
        truncated += max(0, len(graph.edges) - max_edges)
        if edges:
            edge_index[row, :, : len(edges)] = torch.tensor([(h, t) for h, t, _ in edges]).t()
            edge_type[row, : len(edges)] = torch.tensor([relation for _, _, relation in edges])
            edge_mask[row, : len(edges)] = 1
        source[row], target[row] = graph.source, graph.target
    return {
        "edge_index": edge_index,
        "edge_type": edge_type,
        "edge_mask": edge_mask,
        "source": source,
        "target": target,
    }, truncated


def prepare_split(
    release: EmerGNNRelease,
    split: str,
    emergnn_to_canonical: dict[int, str],
    structure: dict[str, torch.Tensor],
    text: dict[str, torch.Tensor],
    atc: dict[str, list[str]],
    atc_vocabulary: ATCVocabulary,
    morgan: dict[int, torch.Tensor],
    max_codes: int,
    max_edges: int | None,
):
    records = release.read_ddi(split)
    missing = set()
    for row in records:
        for drug in (row.head, row.tail):
            canonical = emergnn_to_canonical.get(drug)
            if canonical is None or canonical not in structure or canonical not in text or drug not in morgan:
                missing.add((drug, canonical))
    if missing:
        raise ValueError(f"Missing mapped features for {len(missing)} drugs: {sorted(missing)[:10]}")

    graph = KnowledgeGraph(cumulative_kg(release, split), add_inverse=True)
    subgraphs = [graph.path_subgraph(row.head, row.tail, max_length=3) for row in records]
    graph_tensors, truncated = pad_subgraphs(subgraphs, max_edges)
    canonical_pairs = [
        (emergnn_to_canonical[row.head], emergnn_to_canonical[row.tail]) for row in records
    ]
    graph_tensors["endpoint_features"] = torch.stack(
        [torch.stack([morgan[row.head], morgan[row.tail]]) for row in records]
    )
    labels = (
        torch.tensor([row.labels[0] for row in records], dtype=torch.long)
        if release.dataset == "drugbank"
        else torch.tensor([row.labels for row in records], dtype=torch.float32)
    )
    return {
        "drug_ids": torch.tensor([[row.head, row.tail] for row in records], dtype=torch.long),
        "structural_pair": torch.stack(
            [torch.cat([structure[head], structure[tail]]) for head, tail in canonical_pairs]
        ),
        "functional_pair": torch.stack(
            [torch.cat([text[head], text[tail]]) for head, tail in canonical_pairs]
        ),
        "atc_codes": torch.tensor(
            [
                [
                    atc_vocabulary.encode(atc.get(head, []), max_codes),
                    atc_vocabulary.encode(atc.get(tail, []), max_codes),
                ]
                for head, tail in canonical_pairs
            ],
            dtype=torch.long,
        ),
        "graph": graph_tensors,
        "labels": labels,
    }, {
        "pairs": len(records),
        "kg_edges": len(graph.edges),
        "max_local_edges": max((len(item.edges) for item in subgraphs), default=0),
        "truncated_edges": truncated,
        "num_relation_types": max((r for _, _, r in graph.edges), default=-1) + 1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-audited M2DDI tensor splits")
    parser.add_argument("--dataset", choices=["drugbank", "twosides"], required=True)
    parser.add_argument("--setting", required=True, help="Official EmerGNN folder, e.g. S0_1/S1_1/S2_1")
    parser.add_argument("--task-root", type=Path, required=True)
    parser.add_argument("--crosswalk", type=Path, required=True)
    parser.add_argument("--structure-features", type=Path, required=True)
    parser.add_argument("--text-features", type=Path, required=True)
    parser.add_argument("--atc", type=Path, required=True)
    parser.add_argument("--morgan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-codes", type=int, default=8)
    parser.add_argument("--max-edges", type=int, default=None)
    args = parser.parse_args()

    release = EmerGNNRelease(args.task_root, args.dataset, args.setting)
    identity_audit = release.validate_identity_split()
    identities, missing = build_unified_id_map(release.id_map(), read_identity_table(args.crosswalk))
    if missing:
        raise ValueError(
            f"Crosswalk is incomplete ({len(missing)} IDs). Resolve before encoding: {missing[:10]}"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    write_unified_id_map(args.output / "drug_id_map.tsv", identities)
    emergnn_to_canonical = {item.emergnn_id: item.canonical_id for item in identities}
    structure, structure_meta = load_feature_cache(args.structure_features)
    text, text_meta = load_feature_cache(args.text_features)
    atc = load_atc(args.atc)
    atc_vocabulary = ATCVocabulary()
    atc_vocabulary.fit(atc)
    morgan = load_morgan(args.morgan, args.dataset)

    split_stats = {}
    for split in ("train", "valid", "test"):
        tensors, stats = prepare_split(
            release,
            split,
            emergnn_to_canonical,
            structure,
            text,
            atc,
            atc_vocabulary,
            morgan,
            args.max_codes,
            args.max_edges,
        )
        torch.save(tensors, args.output / f"{split}.pt")
        split_stats[split] = stats

    metadata = {
        "dataset": args.dataset,
        "setting": args.setting,
        "identity_audit": identity_audit,
        "source_sha256": release.provenance(),
        "crosswalk_sha256": sha256(args.crosswalk),
        "atc_sha256": sha256(args.atc),
        "morgan_sha256": sha256(args.morgan),
        "structure_features": structure_meta,
        "text_features": text_meta,
        "atc_vocabulary": atc_vocabulary.token_to_id,
        "split_stats": split_stats,
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    relation_types = max(stats["num_relation_types"] for stats in split_stats.values())
    (args.output / "model_overrides.yaml").write_text(
        "model:\n"
        f"  num_atc_tokens: {max(atc_vocabulary.token_to_id.values()) + 1}\n"
        f"  num_relation_types: {relation_types}\n",
        encoding="utf-8",
    )
    print(json.dumps(split_stats, indent=2))


if __name__ == "__main__":
    main()
