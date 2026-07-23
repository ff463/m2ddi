from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from m2ddi.data.emergnn import EmerGNNRelease, sha256


SETTINGS = (
    "S0",
    "S1_1",
    "S1_12",
    "S1_123",
    "S1_1234",
    "S1_12345",
    "S2_1",
    "S2_12",
    "S2_123",
    "S2_1234",
    "S2_12345",
)


def write_rows(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def dataset_root(emergnn_root: Path, dataset: str) -> Path:
    return emergnn_root / ("DrugBank" if dataset == "drugbank" else "TWOSIDES")


def build_crosswalk(release: EmerGNNRelease) -> list[dict[str, str]]:
    rows = []
    twosides_payload = None
    if release.dataset == "twosides":
        path = release.task_root / "data" / "id2drug.json"
        twosides_payload = json.loads(path.read_text(encoding="utf-8"))
    for emergnn_id, source_id in release.id_map().items():
        row = {
            "source_id": source_id,
            "canonical_id": source_id,
            "drugbank_id": source_id if source_id.startswith("DB") else "",
            "pubchem_cid": source_id if source_id.startswith("CID") else "",
            "name": "",
            "smiles": "",
        }
        if release.dataset == "twosides":
            assert twosides_payload is not None
            drug = twosides_payload[str(emergnn_id)]
            row["drugbank_id"] = drug.get("db") or ""
            row["pubchem_cid"] = drug.get("cid") or source_id
            row["smiles"] = drug.get("smiles") or ""
        rows.append(row)
    return rows


def audit_dataset(emergnn_root: Path, dataset: str, output: Path) -> dict:
    root = dataset_root(emergnn_root, dataset)
    release_for_map = EmerGNNRelease(root, dataset, "S0")
    crosswalk = build_crosswalk(release_for_map)
    fields = ["source_id", "canonical_id", "drugbank_id", "pubchem_cid", "name", "smiles"]
    write_rows(output / dataset / "crosswalk.skeleton.tsv", crosswalk, fields)
    write_rows(
        output / dataset / "atc.skeleton.tsv",
        [{"canonical_id": row["canonical_id"], "atc_codes": ""} for row in crosswalk],
        ["canonical_id", "atc_codes"],
    )

    settings = {}
    for setting in SETTINGS:
        release = EmerGNNRelease(root, dataset, setting)
        settings[setting] = {
            "ddi_pairs": {split: len(release.read_ddi(split)) for split in ("train", "valid", "test")},
            "kg_edges": {split: len(release.read_kg(split)) for split in ("train", "valid", "test")},
            "identity_audit": release.validate_identity_split(),
            "source_sha256": release.provenance(),
        }
    result = {
        "dataset": dataset,
        "task_root": str(root),
        "id_count": len(crosswalk),
        "crosswalk_skeleton": str(output / dataset / "crosswalk.skeleton.tsv"),
        "atc_skeleton": str(output / dataset / "atc.skeleton.tsv"),
        "settings": settings,
    }
    (output / dataset / "official_inventory.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap and audit official EmerGNN DDI data")
    parser.add_argument("--emergnn-root", type=Path, default=Path("E:/M2DDI-third-party/EmerGNN"))
    parser.add_argument("--output", type=Path, default=Path("E:/M2DDI-data/interim/emergnn"))
    parser.add_argument(
        "--download-archive",
        type=Path,
        default=Path("E:/M2DDI-data/raw/emergnn/DDI-data.zip"),
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "download_archive": str(args.download_archive),
        "download_archive_sha256": sha256(args.download_archive) if args.download_archive.exists() else None,
        "datasets": {
            dataset: audit_dataset(args.emergnn_root, dataset, args.output)
            for dataset in ("drugbank", "twosides")
        },
        "next_required_inputs": {
            "drugbank": [
                "licensed DrugBank/PubChem SMILES crosswalk for missing structures",
                "functional text table built from a fixed field template",
                "ATC code table",
                "GraphMVP/MoleculeSTM structural feature cache",
                "BioMedBERT-compatible or official SciBERT MoleculeSTM text feature cache",
            ],
            "twosides": [
                "functional text table built from a fixed field template",
                "ATC code table",
                "GraphMVP/MoleculeSTM structural feature cache",
                "BioMedBERT-compatible or official SciBERT MoleculeSTM text feature cache",
            ],
        },
    }
    path = args.output / "bootstrap_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"manifest": str(path), "datasets": list(manifest["datasets"])}, indent=2))


if __name__ == "__main__":
    main()
