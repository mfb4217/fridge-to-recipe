"""Central configuration for the Fridge-to-Recipe project.

All tunable paths, model hyper-parameters and API settings live here so the rest
of the code base stays free of magic constants. Values can be overridden with
environment variables (see ``.env.example``), which keeps secrets out of source
control and makes the project portable between a laptop and Google Colab.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent
FRONTEND_HTML = PACKAGE_DIR / "frontend" / "index.html"


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


# --------------------------------------------------------------------------- #
# Ingredient detection (RetinaNet / Detectron2)
# --------------------------------------------------------------------------- #
# The aicook dataset ships with a leading "ingredients" super-category, so the
# effective class count is 31. The order below must match the training data.
INGREDIENT_CLASSES: list[str] = [
    "ingredients", "apple", "banana", "beef", "blueberries", "bread", "butter",
    "carrot", "cheese", "chicken", "chicken_breast", "chocolate", "corn", "eggs",
    "flour", "goat_cheese", "green_beans", "ground_beef", "ham", "heavy_cream",
    "lime", "milk", "mushrooms", "onion", "potato", "shrimp", "spinach",
    "strawberries", "sugar", "sweet_potato", "tomato",
]
NUM_CLASSES: int = len(INGREDIENT_CLASSES)

# Detectron2 model-zoo config used as the transfer-learning backbone.
DETECTRON2_CONFIG = "COCO-Detection/retinanet_R_50_FPN_3x.yaml"


@dataclass
class DetectionConfig:
    """Runtime configuration for the ingredient detector."""

    model_path: Path = field(
        default_factory=lambda: _env_path("MODEL_PATH", PROJECT_ROOT / "models" / "model_final.pth")
    )
    num_classes: int = NUM_CLASSES
    # A low model-side threshold keeps every candidate box; the meaningful
    # confidence filter is applied in post-processing so results are identical
    # across GPU/CPU (which can differ by tiny floating-point margins).
    model_score_thresh: float = 0.01
    confidence_threshold: float = 0.5
    device: str | None = None  # None -> auto-detect (CUDA if available, else CPU)

    def __post_init__(self) -> None:
        self.model_path = Path(self.model_path)


# --------------------------------------------------------------------------- #
# Recipe API (Spoonacular)
# --------------------------------------------------------------------------- #
SPOONACULAR_API_KEY = os.environ.get("SPOONACULAR_API_KEY", "")
SPOONACULAR_CACHE_DIR = _env_path(
    "SPOONACULAR_CACHE_DIR", PROJECT_ROOT / ".spoonacular_cache"
)


# --------------------------------------------------------------------------- #
# Web application
# --------------------------------------------------------------------------- #
UPLOAD_FOLDER = _env_path("UPLOAD_FOLDER", PROJECT_ROOT / "uploads")
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "50"))
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp"}
DEFAULT_PORT = int(os.environ.get("PORT", "5001"))
