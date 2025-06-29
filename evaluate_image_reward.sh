#!/bin/bash

source activate base
conda activate CurveFlow

PROMPT_DIR="/path/to/datasets/coco17/validation"
PROMPT_DIR="/PHShome/yl535/project/python/datasets/coco17/validation"
OUTPUT_JSON='coco17_imgreward_results.json'

GEN_IMAGE_DIR=(
            'output/coco17_no_reweight/checkpoint-26000/generated_images_coco17'
            'output/coco17_lognorm/checkpoint-26000/generated_images_coco17'
            'output/coco17_cosmap/checkpoint-26000/generated_images_coco17'
            'output/coco17_modesample/checkpoint-26000/generated_images_coco17'
            'output/coco17_proposed_lambda100/checkpoint-26000/generated_images_coco17'
            'output/coco17_proposed_lambda01/checkpoint-26000/generated_images_coco17'
            'output/coco17_proposed_lambda10/checkpoint-26000/generated_images_coco17'
            'output/coco17_proposed_lambda1/checkpoint-26000/generated_images_coco17'
                 )
                 

for (( i=0; i<${#GEN_IMAGE_DIR[@]}; i++ ));
do
    PARENT_FOLDER=$(dirname "${GEN_IMAGE_DIR[$i]}")
    FULL_PATH="${PARENT_FOLDER}/${OUTPUT_JSON}"
    python evaluate_image_reward.py \
    --caption_dir=${PROMPT_DIR} \
    --image_dir=${GEN_IMAGE_DIR[$i]} \
    --output=${FULL_PATH}
done