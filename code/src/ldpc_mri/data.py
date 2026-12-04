"""Test-set listing for the preprocessed brain-MRI datasets.

Layout (as produced by the preprocessing notebooks):
``<data_dir>/<class_name>/<file>.jpg`` with the class order fixed by the
classifier checkpoints: glioma, meningioma, notumor, pituitary.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


@dataclass(frozen=True)
class ImageRecord:
    image_id: str      # "<class>/<file name>", stable key across all outputs
    path: Path
    label: int


def list_images(data_dir: Path, classes: list[str],
                max_per_class: int | None = None) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    for label, cls in enumerate(classes):
        folder = Path(data_dir) / cls
        if not folder.is_dir():
            raise FileNotFoundError(f"missing class folder {folder} (run scripts/fetch_data.py)")
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if max_per_class is not None:
            files = files[:max_per_class]
        records += [ImageRecord(f"{cls}/{p.name}", p, label) for p in files]
    return records
