from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetSplit:
    split_id: str
    seed: int
    dataset_version: str
    assignments: dict[str, str]


def load_split(split_id: str, splits_dir: str | Path = "data/processed/splits") -> DatasetSplit:
    path = Path(splits_dir) / f"{split_id}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("split_id") != split_id:
        raise ValueError(f"{path}: split_id does not match the requested ID")

    assignments = payload.get("assignments")
    if not isinstance(assignments, dict) or not assignments:
        raise ValueError(f"{path}: missing or empty assignments")
    invalid = {
        partition
        for partition in assignments.values()
        if partition not in {"train", "validation", "test"}
    }
    if invalid:
        raise ValueError(f"{path}: invalid partition values: {sorted(invalid)}")

    return DatasetSplit(
        split_id=split_id,
        seed=int(payload["seed"]),
        dataset_version=str(payload["dataset_version"]),
        assignments=assignments,
    )
