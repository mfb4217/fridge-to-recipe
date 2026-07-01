"""Launch the Fridge-to-Recipe web application.

Usage::

    python scripts/run_server.py            # http://localhost:5001
    python scripts/run_server.py --port 8080

Requires ``SPOONACULAR_API_KEY`` (see .env.example) and the trained model weights
(see scripts/download_model.py).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fridge_to_recipe.app import create_app  # noqa: E402
from fridge_to_recipe.config import DEFAULT_PORT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    app = create_app()
    print(f"Serving Fridge-to-Recipe at http://localhost:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
