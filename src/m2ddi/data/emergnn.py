from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DDIRecord:
    head: int
    tail: int
    labels: tuple[int, ...]
    positive: bool = True


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class EmerGNNRelease:
    """Reader for the exact file layout released with EmerGNN v1.0.0."""

    def __init__(self, task_root: Path, dataset: str, setting: str) -> None:
        self.task_root = task_root
        self.dataset = dataset.lower()
        self.setting = setting
        self.split_dir = task_root / "data" / setting
        if self.dataset not in {"drugbank", "twosides"}:
            raise ValueError("dataset must be drugbank or twosides")
        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"Missing official EmerGNN split directory: {self.split_dir}")

    def ddi_path(self, split: str) -> Path:
        return self.split_dir / f"{split}_ddi.txt"

    def kg_path(self, split: str) -> Path:
        return self.split_dir / f"{split}_KG.txt"

    def read_ddi(self, split: str) -> list[DDIRecord]:
        path = self.ddi_path(split)
        records: list[DDIRecord] = []
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                fields = line.strip().split("\t")
                if not fields or fields == [""]:
                    continue
                try:
                    if self.dataset == "drugbank":
                        if len(fields) == 1:
                            fields = line.split()
                        head, tail, label = map(int, fields)
                        records.append(DDIRecord(head, tail, (label,)))
                    else:
                        head, tail = int(fields[0]), int(fields[1])
                        labels = tuple(map(int, fields[2].split(",")))
                        records.append(DDIRecord(head, tail, labels, bool(int(fields[3]))))
                except (ValueError, IndexError) as error:
                    raise ValueError(f"Malformed {path}:{line_number}: {line.rstrip()}") from error
        return records

    def read_kg(self, split: str) -> list[tuple[int, int, int]]:
        path = self.kg_path(split)
        triples = []
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    triples.append(tuple(map(int, line.split())))
                except ValueError as error:
                    raise ValueError(f"Malformed {path}:{line_number}: {line.rstrip()}") from error
        return triples

    def id_map(self) -> dict[int, str]:
        name = "node2id.json" if self.dataset == "drugbank" else "id2drug.json"
        path = self.task_root / "data" / name
        payload = json.loads(path.read_text(encoding="utf-8"))
        if self.dataset == "drugbank":
            return {int(value): key for key, value in payload.items()}
        return {int(key): str(value["cid"]) for key, value in payload.items()}

    def validate_identity_split(self, strict: bool = False) -> dict:
        train = self.read_ddi("train")
        train_drugs = {drug for row in train for drug in (row.head, row.tail)}
        violations = 0
        evaluated = 0
        seen_endpoint_distribution: dict[str, dict[int, int]] = {}
        for split in ("valid", "test"):
            seen_endpoint_distribution[split] = {0: 0, 1: 0, 2: 0}
            for row in self.read_ddi(split):
                seen = int(row.head in train_drugs) + int(row.tail in train_drugs)
                seen_endpoint_distribution[split][seen] += 1
                expected = {"S0": None, "S1": 1, "S2": 0}[self.setting[:2]]
                if expected is not None and seen != expected:
                    violations += 1
                evaluated += 1
        if strict and violations:
            raise ValueError(
                f"{self.setting} identity leakage/contract violation: {violations}/{evaluated} pairs"
            )
        return {
            "train_drugs": len(train_drugs),
            "evaluated_pairs": evaluated,
            "violations": violations,
            "strict": strict,
            "seen_endpoint_distribution": seen_endpoint_distribution,
        }

    def provenance(self) -> dict:
        files = [self.ddi_path(x) for x in ("train", "valid", "test")]
        files += [self.kg_path(x) for x in ("train", "valid", "test")]
        return {str(path): sha256(path) for path in files}
