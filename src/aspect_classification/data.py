from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ASPECT_LABELS = (
    "presentation",
    "content",
    "design",
    "general",
    "communication",
    "structure",
)
RAW_ASPECT_COLUMNS = {
    "presentation": "Présentation",
    "content": "Contenu",
    "design": "Design",
    "general": "Général",
    "communication": "Communication",
    "structure": "Structure",
}
TEXT_COLUMN = "Commentaire"


@dataclass(frozen=True)
class AspectComment:
    comment_id: str
    text: str
    labels: tuple[int, int, int, int, int, int]
    is_duplicate_of: str | None = None


@dataclass
class AspectValidationReport:
    total_rows: int
    label_counts: dict[str, int]
    duplicate_groups: dict[str, list[str]]
    conflicting_groups: dict[str, dict[str, tuple[int, int, int, int, int, int]]]


def load_aspect_dataset(path: str | Path) -> tuple[list[AspectComment], AspectValidationReport]:
    df = pd.read_csv(path)
    required = [TEXT_COLUMN, *RAW_ASPECT_COLUMNS.values()]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns: {missing}")

    first_id_by_text: dict[str, str] = {}
    label_by_id: dict[str, tuple[int, int, int, int, int, int]] = {}
    comments: list[AspectComment] = []
    duplicate_groups: dict[str, list[str]] = {}
    counts = {name: 0 for name in ASPECT_LABELS}

    for i, row in df.iterrows():
        comment_id = f"row-{i:05d}"
        text = row[TEXT_COLUMN]
        if pd.isna(text) or not str(text).strip():
            raise ValueError(f"{path}: row {i} has an empty Commentaire")
        text = str(text).strip()

        labels = tuple(int(row[RAW_ASPECT_COLUMNS[name]]) for name in ASPECT_LABELS)
        if any(value not in (0, 1) for value in labels):
            raise ValueError(f"{path}: row {i} has an invalid Aspect 0/1 label vector: {labels}")

        duplicate_of = first_id_by_text.get(text)
        if duplicate_of is None:
            first_id_by_text[text] = comment_id
        else:
            duplicate_groups.setdefault(duplicate_of, []).append(comment_id)

        label_by_id[comment_id] = labels
        for name, value in zip(ASPECT_LABELS, labels):
            counts[name] += value
        comments.append(AspectComment(comment_id, text, labels, duplicate_of))

    conflicting_groups: dict[str, dict[str, tuple[int, int, int, int, int, int]]] = {}
    for representative, members in duplicate_groups.items():
        labels_by_id = {representative: label_by_id[representative]}
        labels_by_id.update({member: label_by_id[member] for member in members})
        if len(set(labels_by_id.values())) > 1:
            conflicting_groups[representative] = labels_by_id

    return comments, AspectValidationReport(
        total_rows=len(comments),
        label_counts=counts,
        duplicate_groups=duplicate_groups,
        conflicting_groups=conflicting_groups,
    )


def aspect_dataset_version(comments: list[AspectComment]) -> str:
    digest = hashlib.sha256()
    for comment in sorted(comments, key=lambda item: item.comment_id):
        digest.update(comment.comment_id.encode())
        digest.update(b"|")
        digest.update(comment.text.encode())
        digest.update(b"|")
        digest.update(",".join(str(value) for value in comment.labels).encode())
        digest.update(b"\n")
    return digest.hexdigest()[:16]
