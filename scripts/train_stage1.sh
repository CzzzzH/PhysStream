#!/bin/bash
# Stage 1 (bidirectional model) on one node with 8 GPUs (NUM_GPUS=N bash ... for another number of GPUs; gradient
# accumulation keeps the global batch). Paths / hyper-parameters: configs/stage1_train.yaml; extra arguments
# override config entries, e.g. `bash scripts/train_stage1.sh max_steps=100`.
accelerate launch --config_file configs/accelerate/ddp.yaml --num_processes ${NUM_GPUS:-8} train_stage1.py "$@"
