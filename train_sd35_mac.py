"""
Fine-tuning LoRA SD 3.5 on Mac (MPS) with a small set of fundus images.

Usage:
  1. Put your ~40 fundus images in: data/fundus_40/
  2. Optional: set PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 to reduce MPS memory use
  3. Run: python train_sd35_mac.py

Config: config/sd35-fundus-mac.json
Data:   config/local_fundus_sd35_mac_40img.json (single fixed prompt for all images)
"""
import json
import logging
import os

from helpers.configuration.json_file import normalize_args
from helpers.training.trainer import Trainer

logger = logging.getLogger("CurveFlow")
logger.setLevel(logging.INFO)


if __name__ == "__main__":
    config_path = "./config/sd35-fundus-mac.json"
    with open(config_path, "r") as f:
        config = json.load(f)

    os.makedirs(config["output_dir"], exist_ok=True)
    cli_args = normalize_args(config)

    trainer = Trainer(config=cli_args)
    try:
        trainer.run()
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user.")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise

    logger.info("Training terminé !")
