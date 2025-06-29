#!/bin/bash

source activate base
conda activate CurveFlow

ORG_IMAGE_DIR="/PHShome/yl535/project/python/datasets/coco17/validation"
PROMPT_DIR="/PHShome/yl535/project/python/datasets/coco17/validation"
RESULT_FILE='img_quality_metrics_.txt'

# GEN_IMAGE_DIR=(
#             'output/coco17_no_reweight/checkpoint-26000/generated_images_coco17'
#             'output/coco17_lognorm/checkpoint-26000/generated_images_coco17'
#             'output/coco17_cosmap/checkpoint-26000/generated_images_coco17'
#             'output/coco17_modesample/checkpoint-26000/generated_images_coco17'
#             'output/coco17_proposed_lambda100/checkpoint-26000/generated_images_coco17'
#             'output/coco17_proposed_lambda01/checkpoint-26000/generated_images_coco17'
#             'output/coco17_proposed_lambda10/checkpoint-26000/generated_images_coco17'
#             'output/coco17_proposed_lambda1/checkpoint-26000/generated_images_coco17'
#                  )
GEN_IMAGE_DIR=(
            # 'output/coco17_no_reweight/checkpoint-20000/generated_images_coco17'
            # 'output/coco17_lognorm/checkpoint-20000/generated_images_coco17'
            # 'output/coco17_proposed_lambda001/checkpoint-26000/generated_images_coco17'
            # 'output/coco17_proposed_lambda100/checkpoint-20000/generated_images_coco17'
            # 'output/coco17_proposed_lambda01/checkpoint-20000/generated_images_coco17'
            # 'output/coco17_cosmap/checkpoint-20000/generated_images_coco17'
            # 'output/coco17_proposed_lambda10/checkpoint-20000/generated_images_coco17'
            # 'output/coco17_proposed_lambda1/checkpoint-20000/generated_images_coco17'
            # 'output/coco17_modesample/checkpoint-26000/generated_images_coco17'
            # 'output/coco17_proposed_lambda01_gpoints100/checkpoint-26000/generated_images_coco17'
            # 'output/coco17_proposed_lambda01_gpoints100/checkpoint-20000/generated_images_coco17'
            # 'output_june21/coco17_proposed_lambda01/checkpoint-26000/generated_images_coco17'
            '/PHShome/yl535/project/python/flow_matching_diffusion/flow_reweighting/output_iccv/coco17_lognorm/checkpoint-26000/generated_images_coco17'
                 )

                 

for (( i=0; i<${#GEN_IMAGE_DIR[@]}; i++ ));
do
    python evaluate_on_image_generation.py \
    --prompt_dir=${PROMPT_DIR} \
    --gt_img_dir=${ORG_IMAGE_DIR} \
    --gen_img_dir=${GEN_IMAGE_DIR[$i]}
done