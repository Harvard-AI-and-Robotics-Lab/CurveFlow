# CurveFlow: Curvature-Guided Flow Matching for Image Generation

This project is built upon [SimpleTuner](https://github.com/bghira/SimpleTuner).

## Install Prerequisites
```
conda create --name CurveFlow python=3.11
pip install -r requirements.txt
```

## Download Datasets
```angular2html
python scripts/download_coco17.py
python scripts/download_coco14.py
```

## Login to huggingface
```
huggingface-cli login
```

## Fine-Tuning

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 CONFIG_ENV_FILE='config/config_base.env' CONFIG_JSON_FILE='config/config_coco17.json' CONFIG_BACKEND=json DISABLE_UPDATES=1 ./train.sh
CUDA_VISIBLE_DEVICES=0,1,2,3 CONFIG_ENV_FILE='config/config_base.env' CONFIG_JSON_FILE='config/config_coco17.json' CONFIG_BACKEND=json DISABLE_UPDATES=1 ./train_npd.sh
CUDA_VISIBLE_DEVICES=0,1,2,3 CONFIG_ENV_FILE='config/config_rw_base.env' CONFIG_JSON_FILE='config/config_coco17_lognorm.json' CONFIG_BACKEND=json DISABLE_UPDATES=1 ./train_lossreweight.sh
CUDA_VISIBLE_DEVICES=0,1,2,3 CONFIG_ENV_FILE='config/config_proposed.env' CONFIG_JSON_FILE='config/config_proposed.json' CONFIG_BACKEND=json DISABLE_UPDATES=1 ./train_proposed.sh
```

## Inference
```bash
CUDA_VISIBLE_DEVICES=0 bash ./inference.sh
```

## Evaluation on Image Quality and Image-Text Alignment
```bash
bash ./evaluate_on_image_generation.sh
```

## Evaluation on Image Reward
```bash
bash ./evaluate_image_reward.sh
```

## Evaluation on PickScore
```bash
bash ./evaluate_pickscore.sh
```

## Evaluation on Image-To-Text Semantics Consistency with BLIP v2
```bash
# This would generate captions bsed on the generated images
bash ./evaluate_with_blip_caption.sh
```

## Evaluation on CLAIR
```bash
bash ./evaluate_CLAIR_with_generated_captions.sh
```

## Qualitative Examples

<p float="left">
  <img src="fig/merged_000000001993_annotated.png" width="800" />

  <img src="fig/merged_000000002431_annotated.png" width="800" /> 
  
  <img src="fig/merged_000000002592_annotated.png" width="800" />
</p>

### Citation

If you find this work useful, please cite:

```bibtex
@article{luo2025curveflow,
  title={Curveflow: Curvature-guided flow matching for image generation},
  author={Luo, Yan and Du, Drake and Huang, Hao and Fang, Yi and Wang, Mengyu},
  journal={arXiv preprint arXiv:2508.15093},
  year={2025}
}
```
