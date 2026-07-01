"""Evaluate a trained RetinaNet checkpoint on the aicook dataset.

Produces COCO metrics (AP / AP50 / AP75 and per-class AP), a training-loss plot
and a confusion matrix. Example::

    python training/evaluate.py \
        --data-root data/fridge_image \
        --weights models/model_final.pth \
        --output-dir models/output_retinanet
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from dataset import DATASET_NAMES, register_aicook  # noqa: E402
from fridge_to_recipe.config import DETECTRON2_CONFIG, NUM_CLASSES  # noqa: E402


def _build_predictor(weights: str, score_thresh: float = 0.5):
    import torch
    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(DETECTRON2_CONFIG))
    cfg.MODEL.WEIGHTS = weights
    cfg.MODEL.RETINANET.NUM_CLASSES = NUM_CLASSES
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = score_thresh
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    return DefaultPredictor(cfg), cfg


def coco_evaluation(predictor, cfg, dataset_name: str) -> dict:
    from detectron2.data import MetadataCatalog, build_detection_test_loader
    from detectron2.evaluation import COCOEvaluator, inference_on_dataset

    evaluator = COCOEvaluator(dataset_name, output_dir=cfg.OUTPUT_DIR)
    loader = build_detection_test_loader(cfg, dataset_name)
    results = inference_on_dataset(predictor.model, loader, evaluator)

    bbox = results["bbox"]
    print("\n=== Overall Metrics ===")
    for metric in ("AP", "AP50", "AP75"):
        print(f"{metric}: {bbox[metric]:.2f}")

    print("\n=== Per-Class AP ===")
    for cls_name in MetadataCatalog.get(dataset_name).thing_classes:
        key = f"AP-{cls_name}"
        if key in bbox:
            print(f"{cls_name}: {bbox[key]:.2f}")
    return results


def plot_training_losses(metrics_file: Path, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    metrics = [json.loads(line) for line in metrics_file.read_text().splitlines()]
    entries = [m for m in metrics if "total_loss" in m]
    iterations = [m["iteration"] for m in entries]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (key, title) in zip(
        axes,
        [("total_loss", "Total Loss"), ("loss_cls", "Classification Loss"),
         ("loss_box_reg", "Box Regression Loss")],
    ):
        ax.plot(iterations, [m.get(key, 0) for m in entries])
        ax.set_title(title)
        ax.set_xlabel("Iteration")
    fig.tight_layout()
    fig.savefig(output_path)
    print(f"Saved training-loss plot to {output_path}")


def _iou(box_a, box_b) -> float:
    x1, y1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x2, y2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def confusion_matrix(predictor, dataset_name: str, output_path: Path, iou_threshold: float = 0.5) -> None:
    import cv2
    import matplotlib.pyplot as plt
    from detectron2.data import DatasetCatalog, MetadataCatalog

    thing_classes = MetadataCatalog.get(dataset_name).thing_classes
    n = len(thing_classes)
    matrix = np.zeros((n + 1, n + 1), dtype=int)  # extra row/col for background

    for record in DatasetCatalog.get(dataset_name):
        outputs = predictor(cv2.imread(record["file_name"]))["instances"]
        pred_boxes = outputs.pred_boxes.tensor.cpu().numpy()
        pred_classes = outputs.pred_classes.cpu().numpy()

        gt_boxes = np.array([a["bbox"] for a in record["annotations"]], dtype=float)
        gt_classes = np.array([a["category_id"] for a in record["annotations"]])
        if len(gt_boxes):  # convert xywh -> xyxy
            gt_boxes[:, 2] += gt_boxes[:, 0]
            gt_boxes[:, 3] += gt_boxes[:, 1]

        matched: set[int] = set()
        for p_box, p_cls in zip(pred_boxes, pred_classes):
            best_iou, best_idx = 0.0, -1
            for idx, g_box in enumerate(gt_boxes):
                if idx in matched:
                    continue
                iou = _iou(p_box, g_box)
                if iou > best_iou:
                    best_iou, best_idx = iou, idx
            if best_iou >= iou_threshold:
                matrix[gt_classes[best_idx], p_cls] += 1
                matched.add(best_idx)
            else:
                matrix[n, p_cls] += 1  # false positive
        for idx, g_cls in enumerate(gt_classes):
            if idx not in matched:
                matrix[g_cls, n] += 1  # false negative

    labels = list(thing_classes) + ["Background"]
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title("Confusion Matrix")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, matrix[i, j], ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(output_path)
    print(f"Saved confusion matrix to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output-dir", default="models/output_retinanet")
    parser.add_argument("--split", default="valid", choices=list(DATASET_NAMES))
    args = parser.parse_args()

    register_aicook(args.data_root)
    predictor, cfg = _build_predictor(args.weights)
    cfg.OUTPUT_DIR = args.output_dir
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    dataset_name = DATASET_NAMES[args.split]

    coco_evaluation(predictor, cfg, dataset_name)

    metrics_file = Path(args.output_dir) / "metrics.json"
    if metrics_file.exists():
        plot_training_losses(metrics_file, Path(args.output_dir) / "training_losses.png")

    confusion_matrix(predictor, dataset_name, Path(args.output_dir) / "confusion_matrix.png")


if __name__ == "__main__":
    main()
