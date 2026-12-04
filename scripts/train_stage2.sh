#!/bin/bash
# Stage 2 (causal model) on one node with 8 GPUs (NUM_GPUS=N bash ... for another number of GPUs; gradient
# accumulation keeps the global batch). Paths / hyper-parameters: configs/stage2_train.yaml; extra arguments
# override config entries, e.g. `bash scripts/train_stage2.sh max_steps=100`.
# The initialization (init_checkpoint) is built once from the Stage-1 checkpoint:
#   python convert_stage1.py models/Wan2.2-TI2V-5B outputs/stage1/step-30000.safetensors outputs/stage2_init.pt
accelerate launch --config_file configs/accelerate/zero2.yaml --num_processes ${NUM_GPUS:-8} train_stage2.py "$@"
