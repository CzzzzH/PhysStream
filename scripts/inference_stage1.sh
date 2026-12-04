#!/bin/bash
# Stage-1 (bidirectional) inference with a trained checkpoint on 8 GPUs (NUM_GPUS=N bash ... for another number),
# e.g. on the test clips:
#   bash scripts/inference_stage1.sh <stage-1 output_dir>/step-30000.safetensors
CHECKPOINT=${1:?usage: bash scripts/inference_stage1.sh <step-XXXXX.safetensors> [key=value ...]}
shift
torchrun --standalone --nproc_per_node ${NUM_GPUS:-8} inference_stage1.py checkpoint=$CHECKPOINT "$@"
