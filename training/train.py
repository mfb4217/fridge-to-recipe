"""Fine-tune RetinaNet on the aicook ingredient-detection dataset.

Example
-------
    python training/train.py \
        --data-root data/fridge_image \
        --output-dir models/output_retinanet \
        --max-iter 3000
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dataset import DATASET_NAMES, register_aicook

# Allow "python training/train.py" to import the installed package or src/ layout.
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from fridge_to_recipe.config import DETECTRON2_CONFIG, NUM_CLASSES  # noqa: E402


def build_config(data_root: str, output_dir: str, args: argparse.Namespace):
    from detectron2 import model_zoo
    from detectron2.config import get_cfg

    register_aicook(data_root)

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(DETECTRON2_CONFIG))
    cfg.DATASETS.TRAIN = (DATASET_NAMES["train"],)
    cfg.DATASETS.TEST = (DATASET_NAMES["valid"],)
    cfg.DATALOADER.NUM_WORKERS = args.num_workers
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(DETECTRON2_CONFIG)
    cfg.MODEL.RETINANET.NUM_CLASSES = NUM_CLASSES
    cfg.SOLVER.IMS_PER_BATCH = args.batch_size
    cfg.SOLVER.BASE_LR = args.lr
    cfg.SOLVER.MAX_ITER = args.max_iter
    cfg.SOLVER.CHECKPOINT_PERIOD = args.checkpoint_period
    cfg.OUTPUT_DIR = output_dir
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="Path to the unzipped aicook dataset")
    parser.add_argument("--output-dir", default="models/output_retinanet")
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--checkpoint-period", type=int, default=500)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    from detectron2.engine import DefaultTrainer

    cfg = build_config(args.data_root, args.output_dir, args)
    trainer = DefaultTrainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()
    print(f"Training complete. Checkpoints written to {cfg.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
