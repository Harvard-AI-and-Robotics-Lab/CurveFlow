# LoRA SD 3.5 fundus – 40 images, Mac (M3 Pro)

Fine-tuning **Stable Diffusion 3.5** with **LoRA** sur un petit jeu de **40 images** de fond d’œil, **sans annotations** : un seul prompt fixe pour toutes les images (adaptation de domaine / style).

## Prérequis

- Environnement conda `CurveFlow` (voir README principal)
- PyTorch avec support MPS (Apple Silicon)
- ~18 Go RAM / mémoire unifiée recommandés

## 1. Préparer les images

- Crée le dossier des images :
  ```bash
  mkdir -p data/fundus_40
  ```
- Copie tes **40 images** (PNG/JPG) dans `data/fundus_40/`.

Aucun fichier de caption (`.txt`) ni métadonnées : le même prompt texte est utilisé pour toutes les images (voir config data backend).

## 2. Lancer l’entraînement

```bash
# Optionnel : réduire l’usage mémoire MPS
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

python train_sd35_mac.py
```

- **Config principale** : `config/sd35-fundus-mac.json`  
  (steps, batch size, LoRA rank, output dir, etc.)
- **Config données** : `config/local_fundus_sd35_mac_40img.json`  
  (dossier `data/fundus_40`, prompt fixe, pas de captions par image)

L’entraînement peut prendre **plusieurs heures** sur M3 Pro (batch size 1, ~400 steps). Les checkpoints LoRA sont enregistrés dans `./checkpoints/sd35-fundus-mac/`.

## 3. Utiliser le LoRA après entraînement

Après le run, charge le LoRA dans ton pipeline d’inférence (ex. `inference_sd35_local.py` ou le script du repo qui charge des poids LoRA) et utilise le même type de prompt que pendant l’entraînement pour des résultats cohérents.

## 4. Ajuster

- **Nombre de steps** : `max_train_steps` dans `config/sd35-fundus-mac.json` (ex. 300–500 pour 40 images).
- **Prompt fixe** : `instance_prompt` dans `config/local_fundus_sd35_mac_40img.json`.
- **Dossier d’images** : `instance_data_dir` dans le même fichier (ex. `data/fundus_40`).

Si tu ajoutes plus d’images ou des captions par image plus tard, tu peux passer à `caption_strategy`: `"filename"` ou `"textfile"` et adapter la config en conséquence.
