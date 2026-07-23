from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DrugIdentity:
    canonical_id: str
    emergnn_id: int
    drugbank_id: str | None = None
    pubchem_cid: str | None = None
    name: str | None = None
    smiles: str | None = None


def read_identity_table(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t" if path.suffix == ".tsv" else ","))
    required = {"source_id", "canonical_id"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} must contain columns {sorted(required)}")
    result = {}
    for row in rows:
        source = row["source_id"].strip()
        if source in result and result[source]["canonical_id"] != row["canonical_id"].strip():
            raise ValueError(f"Conflicting mapping for {source}")
        result[source] = {key: (value or "").strip() for key, value in row.items()}
    return result


def build_unified_id_map(
    emergnn_ids: dict[int, str], crosswalk: dict[str, dict[str, str]]
) -> tuple[list[DrugIdentity], list[str]]:
    identities, missing = [], []
    for integer_id, source_id in sorted(emergnn_ids.items()):
        row = crosswalk.get(source_id)
        if row is None:
            missing.append(source_id)
            continue
        identities.append(
            DrugIdentity(
                canonical_id=row["canonical_id"],
                emergnn_id=integer_id,
                drugbank_id=row.get("drugbank_id") or None,
                pubchem_cid=row.get("pubchem_cid") or None,
                name=row.get("name") or None,
                smiles=row.get("smiles") or None,
            )
        )
    return identities, missing


def write_unified_id_map(path: Path, identities: list[DrugIdentity]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(asdict(identities[0]).keys()) if identities else list(DrugIdentity.__annotations__)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(asdict(item) for item in identities)

