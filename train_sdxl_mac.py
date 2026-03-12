import json
import logging
import os

from helpers.configuration.json_file import normalize_args
from helpers.training.trainer import Trainer

logger = logging.getLogger("CurveFlow")
logger.setLevel(logging.INFO)


if __name__ == "__main__":
    config_path = "./config/sdxl-fundus-mac.json"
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

