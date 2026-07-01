"""Flask web application tying detection and recipe search together.

The single-page frontend (``frontend/index.html``) lets a user upload a fridge
photo, review/edit the detected ingredients, and browse recommended recipes.
"""

from __future__ import annotations

import logging
import uuid

from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS

from . import config
from .detection import IngredientDetector
from .recipes import SpoonacularError, SpoonacularRecipeFinder

logger = logging.getLogger(__name__)


def create_app(
    detector: IngredientDetector | None = None,
    recipe_finder: SpoonacularRecipeFinder | None = None,
) -> Flask:
    """Application factory. Dependencies can be injected for testing."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024

    CORS(app)

    config.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

    detector = detector or IngredientDetector()

    # Build the recipe client lazily so the app can start (and routes can be
    # inspected) without a Spoonacular key; a missing key surfaces as a clean 502
    # only when a recipe request is actually made.
    _finder_cache: dict[str, SpoonacularRecipeFinder] = {}
    if recipe_finder is not None:
        _finder_cache["finder"] = recipe_finder

    def get_recipe_finder() -> SpoonacularRecipeFinder:
        if "finder" not in _finder_cache:
            _finder_cache["finder"] = SpoonacularRecipeFinder(
                api_key=config.SPOONACULAR_API_KEY,
                cache_dir=config.SPOONACULAR_CACHE_DIR,
            )
        return _finder_cache["finder"]

    # ------------------------------------------------------------------ #
    # Views
    # ------------------------------------------------------------------ #
    @app.route("/")
    def index() -> Response:
        return Response(config.FRONTEND_HTML.read_text(), mimetype="text/html")

    @app.route("/uploads/<filename>")
    def serve_upload(filename: str):
        return send_from_directory(config.UPLOAD_FOLDER, filename)

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(
            {"error": f"File is too large. Maximum size is {config.MAX_UPLOAD_MB}MB."}
        ), 413

    @app.route("/api/upload", methods=["POST"])
    def upload():
        if "image" not in request.files:
            return jsonify({"error": "No image provided"}), 400

        file = request.files["image"]
        if not file.filename:
            return jsonify({"error": "No file selected"}), 400

        ext = file.filename.rsplit(".", 1)[-1].lower()
        if ext not in config.ALLOWED_EXTENSIONS:
            return jsonify({"error": "Invalid file type"}), 400

        filename = f"{uuid.uuid4().hex}.{ext}"
        filepath = config.UPLOAD_FOLDER / filename
        file.save(filepath)
        logger.info("Saved upload %s", filename)

        try:
            ingredients = detector.detect_ingredients(str(filepath))
        except Exception as exc:  # noqa: BLE001 - surface a friendly message
            logger.exception("Detection failed")
            return jsonify({"error": f"Detection failed: {exc}"}), 500

        return jsonify(
            {"success": True, "image_url": f"/uploads/{filename}", "ingredients": ingredients}
        )

    @app.route("/api/recipes", methods=["POST"])
    def recipes():
        data = request.get_json(silent=True) or {}
        ingredients = data.get("ingredients", [])
        if not ingredients:
            return jsonify({"error": "No ingredients provided"}), 400

        try:
            df = get_recipe_finder().find_recipes(
                ingredients=ingredients,
                cuisine=data.get("cuisine"),
                dish_type=data.get("dish_type"),
                diet=data.get("diet"),
                n_recipes=data.get("n_recipes", 10),
            )
        except SpoonacularError as exc:
            return jsonify({"error": str(exc)}), 502
        except Exception as exc:  # noqa: BLE001
            logger.exception("Recipe search failed")
            return jsonify({"error": str(exc)}), 500

        servings = data.get("servings")
        if servings and not df.empty:
            df = df[df["servings"].between(servings - 2, servings + 4)]

        recipes_list = df.to_dict(orient="records")
        for recipe in recipes_list:
            for key, val in recipe.items():
                if hasattr(val, "item"):  # numpy scalar -> python scalar
                    recipe[key] = val.item()
                elif isinstance(val, float) and val != val:  # NaN
                    recipe[key] = None

        return jsonify({"success": True, "recipes": recipes_list, "count": len(recipes_list)})

    return app
