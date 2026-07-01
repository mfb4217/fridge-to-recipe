# Fridge-to-Recipe 🥕🍳

Turn a photo of your fridge into recipe recommendations. An object-detection model
identifies the ingredients you have, and the [Spoonacular API](https://spoonacular.com/food-api)
suggests recipes that make the most of them while minimising what you still need to buy.

This project was built to tackle household food waste: it lowers the friction of
"what can I actually cook right now?" so ingredients get used before they spoil.

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/model-RetinaNet%20(Detectron2)-orange" alt="RetinaNet">
  <img src="https://img.shields.io/badge/api-Spoonacular-green" alt="Spoonacular">
  <img src="https://img.shields.io/badge/web-Flask-black" alt="Flask">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="MIT">
</p>

---

## How it works

```mermaid
flowchart LR
    A[Fridge photo] --> B[RetinaNet detector<br/>Detectron2]
    B --> C[Ingredient list]
    C --> D{User edits<br/>add / remove}
    D --> E[Spoonacular<br/>recipe search]
    E --> F[Ranked recipes<br/>+ shopping list]
```

1. **Detect** — a RetinaNet (ResNet-50 + FPN) fine-tuned on the
   [aicook](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d) dataset
   (30 ingredient classes) locates and classifies items in the photo.
2. **Refine** — the user confirms, removes, or adds ingredients the model missed
   (the dataset only covers 30 classes, so manual tweaks keep it practical).
3. **Recommend** — ingredients are sent to Spoonacular, which returns recipes
   ranked by fewest missing ingredients, with optional cuisine/diet/dish-type filters.

## Repository layout

```
.
├── src/fridge_to_recipe/       # Reusable Python package
│   ├── config.py               # Central config (paths, classes, env vars)
│   ├── detection.py            # IngredientDetector (RetinaNet inference)
│   ├── recipes.py              # SpoonacularRecipeFinder (cached API client)
│   ├── visualization.py        # Draw detection boxes on an image
│   ├── app.py                  # Flask app factory + API routes
│   └── frontend/index.html     # Single-page UI (Tailwind + vanilla JS)
├── training/
│   ├── dataset.py              # Register the aicook COCO datasets
│   ├── train.py                # Fine-tune RetinaNet
│   └── evaluate.py             # COCO metrics, loss curves, confusion matrix
├── scripts/
│   ├── download_model.py       # Fetch trained weights from Google Drive
│   └── run_server.py           # Launch the web app
├── notebooks/
│   └── recipe_recommendation_end_to_end.ipynb   # Guided walkthrough
├── docs/                       # Project report
├── requirements.txt · pyproject.toml · .env.example
```

## Quickstart

### 1. Install dependencies

```bash
git clone <your-repo-url> && cd fridge-to-recipe
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Detectron2 is not on PyPI — install it from source AFTER torch:
pip install 'git+https://github.com/facebookresearch/detectron2.git'
```

> **Detectron2 tip:** install a PyTorch build that matches your CUDA version first
> (see the [PyTorch install matrix](https://pytorch.org/get-started/locally/)).
> CPU-only inference works but is slow.

### 2. Configure secrets

```bash
cp .env.example .env
# then edit .env and add your Spoonacular API key
export $(grep -v '^#' .env | xargs)   # or use python-dotenv / direnv
```

### 3. Get the model weights

The trained checkpoint (`model_final.pth`, a few hundred MB) is not committed. Either
train your own (below) or download a pre-trained copy:

```bash
python scripts/download_model.py --file-id <GOOGLE_DRIVE_FILE_ID> --output models/model_final.pth
```

### 4. Run the app

```bash
python scripts/run_server.py            # http://localhost:5001
```

Upload a fridge photo, adjust the detected ingredients, set your preferences, and
browse the recommended recipes.

## Using the package directly

```python
from fridge_to_recipe import IngredientDetector, SpoonacularRecipeFinder

detector = IngredientDetector()                       # reads MODEL_PATH
ingredients = detector.detect_ingredients("fridge.jpg")

finder = SpoonacularRecipeFinder(api_key="...")        # or SPOONACULAR_API_KEY
recipes = finder.find_recipes(ingredients, cuisine="italian", n_recipes=5)
print(recipes[["title", "missing_ingredient_count"]])
```

## Training & evaluation

Download the [aicook dataset](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d/dataset/2)
in **COCO** format and unzip it to `data/fridge_image/` (with `train/`, `valid/`,
`test/` subfolders), then:

```bash
# Fine-tune RetinaNet
python training/train.py --data-root data/fridge_image --output-dir models/output_retinanet --max-iter 3000

# COCO metrics + loss curves + confusion matrix
python training/evaluate.py --data-root data/fridge_image --weights models/model_final.pth --output-dir models/output_retinanet
```

Evaluation reports COCO **AP / AP50 / AP75** and per-class AP. A confusion matrix
(computed per best-IoU match) highlights which ingredients are easily confused — a
useful diagnostic even though it ignores box-localisation quality.

## Design decisions

- **Package + scripts + notebook.** Logic lives in an importable package; the
  notebook is a thin, output-free walkthrough. This keeps the repo small and the
  code testable and reusable.
- **Reproducible inference.** Detection scores are rounded before a post-processing
  confidence threshold is applied, and only the top detection per class is kept, so
  results are stable across GPU and CPU runtimes.
- **Config via environment variables.** No secrets or absolute paths in source;
  everything routes through `config.py` and `.env`.
- **Cached API client.** Spoonacular responses are cached on disk to stay within the
  free-tier quota during development.

## Tech stack

Detectron2 · PyTorch · RetinaNet · OpenCV · Flask · Spoonacular API · pandas ·
Tailwind CSS · vanilla JS

## License

Released under the [MIT License](LICENSE).
