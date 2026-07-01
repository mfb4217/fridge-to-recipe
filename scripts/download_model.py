"""Download the trained RetinaNet weights from Google Drive.

Usage::

    python scripts/download_model.py --file-id <GOOGLE_DRIVE_FILE_ID> --output models/model_final.pth

The default output path matches the one the app looks for (``models/model_final.pth``
or wherever the ``MODEL_PATH`` environment variable points).
"""

from __future__ import annotations

import argparse
from pathlib import Path


def download(file_id: str, output: Path) -> None:
    try:
        import gdown
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("gdown is required: pip install gdown") from exc

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        size_mb = output.stat().st_size / (1024 * 1024)
        print(f"Model already present at {output} ({size_mb:.1f} MB) - skipping.")
        return

    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"Downloading model from {url} ...")
    gdown.download(url, str(output), quiet=False)
    if output.exists():
        size_mb = output.stat().st_size / (1024 * 1024)
        print(f"Done. Saved {output} ({size_mb:.1f} MB).")
    else:
        raise SystemExit("Download failed - file not found after download.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file-id", required=True, help="Google Drive file ID")
    parser.add_argument("--output", type=Path, default=Path("models/model_final.pth"))
    args = parser.parse_args()
    download(args.file_id, args.output)


if __name__ == "__main__":
    main()
