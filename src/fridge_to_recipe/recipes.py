"""Spoonacular recipe search client.

Given a list of ingredients, :class:`SpoonacularRecipeFinder` returns recipes that
minimise the number of missing ingredients, with optional cuisine / dish-type /
diet filters. Responses are cached on disk to stay well within the free API tier.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)


class SpoonacularError(Exception):
    """Raised when a Spoonacular API request fails or a filter is invalid."""


class SpoonacularRecipeFinder:
    """Find recipes from the Spoonacular API based on available ingredients."""

    BASE_URL = "https://api.spoonacular.com"

    VALID_CUISINES = {
        "african", "asian", "american", "british", "cajun", "caribbean",
        "chinese", "eastern european", "european", "french", "german",
        "greek", "indian", "irish", "italian", "japanese", "jewish",
        "korean", "latin american", "mediterranean", "mexican",
        "middle eastern", "nordic", "southern", "spanish", "thai", "vietnamese",
    }
    VALID_DISH_TYPES = {
        "main course", "side dish", "dessert", "appetizer", "salad",
        "bread", "breakfast", "soup", "beverage", "sauce", "marinade",
        "fingerfood", "snack", "drink",
    }
    VALID_DIETS = {
        "gluten free", "ketogenic", "vegetarian", "lacto-vegetarian",
        "ovo-vegetarian", "vegan", "pescetarian", "paleo", "primal",
        "low fodmap", "whole30",
    }

    def __init__(self, api_key: str, cache_dir: str | Path = ".spoonacular_cache"):
        if not api_key:
            raise SpoonacularError(
                "A Spoonacular API key is required. Set the SPOONACULAR_API_KEY "
                "environment variable or pass api_key explicitly."
            )
        self.api_key = api_key
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Initialised recipe finder (cache: %s)", self.cache_dir)

    # ------------------------------------------------------------------ #
    # Caching + HTTP
    # ------------------------------------------------------------------ #
    def _cache_key(self, endpoint: str, params: dict) -> str:
        cache_params = {k: v for k, v in params.items() if k != "apiKey"}
        key = f"{endpoint}:{json.dumps(cache_params, sort_keys=True)}"
        return hashlib.md5(key.encode()).hexdigest()

    def _make_request(self, endpoint: str, params: dict, use_cache: bool = True) -> dict:
        params["apiKey"] = self.api_key
        cache_file = self.cache_dir / f"{self._cache_key(endpoint, params)}.json"

        if use_cache and cache_file.exists():
            logger.info("Cache hit for %s", endpoint)
            return json.loads(cache_file.read_text())

        logger.info("Requesting %s", endpoint)
        try:
            response = requests.get(f"{self.BASE_URL}{endpoint}", params=params, timeout=30)
            response.raise_for_status()
        except requests.exceptions.Timeout as exc:
            raise SpoonacularError(f"Request to {endpoint} timed out") from exc
        except requests.exceptions.HTTPError as exc:
            status = response.status_code
            message = {
                401: "Invalid API key",
                402: "API quota exceeded",
                404: f"Endpoint not found: {endpoint}",
            }.get(status, f"HTTP error {status}")
            raise SpoonacularError(message) from exc
        except requests.exceptions.RequestException as exc:
            raise SpoonacularError(f"Request failed: {exc}") from exc

        data = response.json()
        if use_cache:
            cache_file.write_text(json.dumps(data))
        return data

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _validate_filters(
        self, cuisine: Optional[str], dish_type: Optional[str], diet: Optional[str]
    ) -> None:
        checks = (
            (cuisine, self.VALID_CUISINES, "cuisine"),
            (dish_type, self.VALID_DISH_TYPES, "dish_type"),
            (diet, self.VALID_DIETS, "diet"),
        )
        for value, allowed, label in checks:
            if value and value.lower() not in allowed:
                raise SpoonacularError(
                    f"Invalid {label} '{value}'. Valid options: {sorted(allowed)}"
                )

    @staticmethod
    def _ingredient_names(ingredients: list) -> list[str]:
        return [ing.get("name", ing.get("original", "")) for ing in ingredients]

    @staticmethod
    def _format_instructions(analyzed_instructions: list) -> str:
        steps: list[str] = []
        for group in analyzed_instructions:
            if group.get("name"):
                steps.append(f"[{group['name']}]")
            for step in group.get("steps", []):
                steps.append(f"{step.get('number', '')}. {step.get('step', '')}")
        return "\n".join(steps)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def find_recipes(
        self,
        ingredients: list[str],
        cuisine: Optional[str] = None,
        dish_type: Optional[str] = None,
        diet: Optional[str] = None,
        n_recipes: int = 10,
        ignore_pantry: bool = True,
    ) -> pd.DataFrame:
        """Return a DataFrame of recipes sorted by fewest missing ingredients."""
        if not ingredients:
            raise SpoonacularError("ingredients list cannot be empty")
        if not 1 <= n_recipes <= 20:
            raise SpoonacularError("n_recipes must be between 1 and 20")
        self._validate_filters(cuisine, dish_type, diet)

        params = {
            "includeIngredients": ",".join(ingredients),
            "number": n_recipes,
            "sort": "min-missing-ingredients",
            "fillIngredients": True,
            "addRecipeInformation": True,
            "addRecipeInstructions": True,
            "ignorePantry": ignore_pantry,
            "instructionsRequired": True,
        }
        if cuisine:
            params["cuisine"] = cuisine
        if dish_type:
            params["type"] = dish_type
        if diet:
            params["diet"] = diet

        results = self._make_request("/recipes/complexSearch", params).get("results", [])
        if not results:
            logger.warning("No recipes found matching criteria")
            return pd.DataFrame()

        records = [self._recipe_to_record(recipe) for recipe in results]
        df = pd.DataFrame(records)
        return df.sort_values("missing_ingredient_count").reset_index(drop=True)

    def _recipe_to_record(self, recipe: dict) -> dict:
        used = self._ingredient_names(recipe.get("usedIngredients", []))
        missing = self._ingredient_names(recipe.get("missedIngredients", []))
        unused = self._ingredient_names(recipe.get("unusedIngredients", []))
        return {
            "id": recipe.get("id"),
            "title": recipe.get("title"),
            "image": recipe.get("image"),
            "cuisines": recipe.get("cuisines", []),
            "dish_types": recipe.get("dishTypes", []),
            "diets": recipe.get("diets", []),
            "ready_in_minutes": recipe.get("readyInMinutes"),
            "servings": recipe.get("servings"),
            "used_ingredients": used,
            "missing_ingredients": missing,
            "unused_ingredients": unused,
            "used_ingredient_count": recipe.get("usedIngredientCount", len(used)),
            "missing_ingredient_count": recipe.get("missedIngredientCount", len(missing)),
            "instructions": self._format_instructions(recipe.get("analyzedInstructions", [])),
            "source_url": recipe.get("sourceUrl"),
            "summary": recipe.get("summary", ""),
            "health_score": recipe.get("healthScore"),
            "price_per_serving": recipe.get("pricePerServing"),
            "vegetarian": recipe.get("vegetarian"),
            "vegan": recipe.get("vegan"),
            "gluten_free": recipe.get("glutenFree"),
            "dairy_free": recipe.get("dairyFree"),
        }

    def clear_cache(self) -> int:
        """Delete all cached responses and return the number of files removed."""
        count = 0
        for cache_file in self.cache_dir.glob("*.json"):
            cache_file.unlink()
            count += 1
        logger.info("Cleared %d cached responses", count)
        return count
