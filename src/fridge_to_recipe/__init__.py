"""Fridge-to-Recipe: turn a photo of your fridge into recipe recommendations.

The package is split into focused modules:

* :mod:`fridge_to_recipe.detection`     - RetinaNet ingredient detector
* :mod:`fridge_to_recipe.recipes`       - Spoonacular recipe search client
* :mod:`fridge_to_recipe.visualization` - drawing detections on images
* :mod:`fridge_to_recipe.app`           - Flask web application
* :mod:`fridge_to_recipe.config`        - central configuration
"""

from __future__ import annotations

from .config import DetectionConfig
from .detection import Detection, IngredientDetector
from .recipes import SpoonacularError, SpoonacularRecipeFinder

__version__ = "1.0.0"

__all__ = [
    "DetectionConfig",
    "Detection",
    "IngredientDetector",
    "SpoonacularError",
    "SpoonacularRecipeFinder",
]
