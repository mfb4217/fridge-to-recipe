"""Ingredient detection with a fine-tuned RetinaNet (Detectron2).

The :class:`IngredientDetector` wraps a Detectron2 ``DefaultPredictor`` and turns
a fridge photo into a de-duplicated list of ingredient names. The model is loaded
lazily on first use so importing this module stays cheap.

Design notes
------------
* Detection scores are rounded before filtering. GPU and CPU inference can differ
  by ~1e-4, so rounding + a post-processing threshold makes results reproducible
  regardless of the runtime.
* Only the highest-confidence detection per class is kept, which suits the
  downstream use case (a binary "do I have this ingredient?" question) far better
  than raw, duplicated boxes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import DETECTRON2_CONFIG, INGREDIENT_CLASSES, DetectionConfig

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """A single detected ingredient."""

    name: str
    score: float
    box: np.ndarray  # [x1, y1, x2, y2] in pixel coordinates


class IngredientDetector:
    """Detect ingredients in an image using a fine-tuned RetinaNet model."""

    def __init__(self, config: DetectionConfig | None = None):
        self.config = config or DetectionConfig()
        self._predictor = None

    # ------------------------------------------------------------------ #
    # Model loading
    # ------------------------------------------------------------------ #
    @property
    def is_loaded(self) -> bool:
        return self._predictor is not None

    def load(self) -> None:
        """Build the Detectron2 predictor. Idempotent."""
        if self.is_loaded:
            return

        # Imported lazily so the package can be imported without Detectron2/torch
        # installed (e.g. to use only the recipe client).
        import torch
        from detectron2 import model_zoo
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor

        model_path = self.config.model_path
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at '{model_path}'. Download them first "
                "(see scripts/download_model.py) or set the MODEL_PATH env var."
            )

        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file(DETECTRON2_CONFIG))
        cfg.MODEL.WEIGHTS = str(model_path)
        cfg.MODEL.RETINANET.NUM_CLASSES = self.config.num_classes
        cfg.MODEL.RETINANET.SCORE_THRESH_TEST = self.config.model_score_thresh
        cfg.MODEL.DEVICE = self.config.device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        logger.info("Loading RetinaNet from %s on %s", model_path, cfg.MODEL.DEVICE)
        self._predictor = DefaultPredictor(cfg)

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def detect(self, image_path: str | Path) -> list[Detection]:
        """Return the detected ingredients, best score per class, sorted desc."""
        self.load()

        import cv2

        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read image from '{image_path}'")
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)

        # DefaultPredictor handles BGR input, resizing and normalisation to match
        # the training pipeline, so no manual preprocessing is required.
        instances = self._predictor(image)["instances"].to("cpu")
        boxes = instances.pred_boxes.tensor.numpy()
        classes = instances.pred_classes.numpy()
        scores = np.round(instances.scores.numpy(), decimals=3)

        keep = scores >= self.config.confidence_threshold
        boxes, classes, scores = boxes[keep], classes[keep], scores[keep]
        if len(scores) == 0:
            return []

        order = np.argsort(-scores, kind="stable")
        boxes, classes, scores = boxes[order], classes[order], scores[order]

        detections: list[Detection] = []
        seen_classes: set[int] = set()
        for box, cls_idx, score in zip(boxes, classes, scores):
            if cls_idx in seen_classes or cls_idx >= len(INGREDIENT_CLASSES):
                continue
            name = INGREDIENT_CLASSES[cls_idx]
            if name.lower() == "ingredients":  # skip the super-category label
                continue
            seen_classes.add(int(cls_idx))
            detections.append(Detection(name=name, score=float(score), box=box))
        return detections

    def detect_ingredients(self, image_path: str | Path) -> list[str]:
        """Convenience wrapper returning just the ingredient names."""
        return [d.name for d in self.detect(image_path)]
