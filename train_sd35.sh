#!/bin/bash

python train.py \
  --config config/sd35-fundus-v1.json \
  --data_backend_config config/local_fundus.json \
  --seed 42

