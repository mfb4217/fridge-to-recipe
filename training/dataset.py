"""Register the aicook COCO datasets with Detectron2.

Dataset: https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d
Download in COCO format and unzip so that the directory looks like::

    <data_root>/
        train/_annotations.coco.json
        valid/_annotations.coco.json
        test/_annotations.coco.json
"""

from __future__ import annotations

from pathlib import Path

DATASET_NAMES = {
    "train": "aicook_train",
    "valid": "aicook_valid",
    "test": "aicook_test",
}


def register_aicook(data_root: str | Path) -> dict[str, str]:
    """Register train/valid/test splits and return the split->name mapping."""
    from detectron2.data import DatasetCatalog
    from detectron2.data.datasets import register_coco_instances

    data_root = Path(data_root)
    for split, name in DATASET_NAMES.items():
        if name in DatasetCatalog.list():
            continue  # already registered
        img_dir = data_root / split
        register_coco_instances(
            name, {}, str(img_dir / "_annotations.coco.json"), str(img_dir)
        )
    return DATASET_NAMES
