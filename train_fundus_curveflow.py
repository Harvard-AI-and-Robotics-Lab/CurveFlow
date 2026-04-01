"""
Fine-tuning with the **CurveFlow** trainer (`helpers.training.trainer_proposed`).

Uses the same JSON style as `train_sd35_gpu.py` (flat keys, no `--` prefix).

Examples (from repo root, after Hugging Face login and data layout):

  # SD 3.5 backbone + CurveFlow + annotated fundus (text files next to images)
  python train_fundus_curveflow.py --config config/sd35-fundus-curveflow.json

  # Flux backbone + CurveFlow (requires FLUX.1-dev access on the Hub)
  python train_fundus_curveflow.py --config config/flux-fundus-curveflow.json

Edit `config/local_fundus_annotated.json` so `instance_data_dir` points to your
images. With `caption_strategy: textfile`, each `image.png` should have `image.txt`
with the caption (SimpleTuner convention).

Cluster: use `config/sd35-fundus-curveflow-cluster.json` (or flux variant) with
`local_fundus_annotated.cluster.json`, or set `FUNDUS_IMAGE_DIR` / `FUNDUS_CACHE_DIR`
to override paths without editing JSON.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys

from helpers.configuration.json_file import normalize_args
from helpers.training.trainer_proposed import Trainer

logger = logging.getLogger("CurveFlow")
logger.setLevel(logging.INFO)

GENERATED_BACKEND = os.path.join("config", ".generated_fundus_data_backend.json")


def _resolve_path_from_cwd(rel_or_abs: str) -> str:
    if os.path.isabs(rel_or_abs):
        return rel_or_abs
    return os.path.normpath(os.path.join(os.getcwd(), rel_or_abs))


def apply_fundus_env_overrides(config: dict) -> dict:
    """If FUNDUS_IMAGE_DIR and/or FUNDUS_CACHE_DIR are set, patch the data backend JSON."""
    img = os.environ.get("FUNDUS_IMAGE_DIR", "").strip()
    cache = os.environ.get("FUNDUS_CACHE_DIR", "").strip()
    if not img and not cache:
        return config
    key = "data_backend_config"
    if key not in config:
        return config
    path = _resolve_path_from_cwd(config[key])
    if not os.path.isfile(path):
        logger.warning("Data backend file not found (skip env override): %s", path)
        return config
    with open(path, encoding="utf-8") as f:
        backends = json.load(f)
    if not isinstance(backends, list):
        return config
    out = copy.deepcopy(backends)
    changed = False
    for block in out:
        if not isinstance(block, dict):
            continue
        if block.get("dataset_type") == "image" and img:
            block["instance_data_dir"] = img
            changed = True
        if block.get("dataset_type") == "text_embeds" and cache:
            block["cache_dir"] = cache
            changed = True
    if not changed:
        return config
    gen_path = _resolve_path_from_cwd(GENERATED_BACKEND)
    os.makedirs(os.path.dirname(gen_path), exist_ok=True)
    with open(gen_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    logger.info("Wrote patched data backend from env: %s", gen_path)
    new_config = dict(config)
    new_config[key] = gen_path
    return new_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Fundus LoRA with CurveFlow trainer_proposed.")
    parser.add_argument(
        "--config",
        default=os.environ.get("FUNDUS_CURVEFLOW_CONFIG", "config/sd35-fundus-curveflow.json"),
        help="Path to training JSON (flat keys, like sd35-fundus-gpu.json).",
    )
    args = parser.parse_args()

    config_path = args.config
    if not os.path.isfile(config_path):
        logger.error("Config not found: %s", config_path)
        sys.exit(1)

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    config = apply_fundus_env_overrides(config)

    os.makedirs(config["output_dir"], exist_ok=True)
    cli_args = normalize_args(config)

    trainer = Trainer(config=cli_args)
    try:
        trainer.run()
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user.")
    except Exception as e:
        logger.error("Training failed: %s", e)
        raise

    logger.info("Training finished.")


if __name__ == "__main__":
    main()
