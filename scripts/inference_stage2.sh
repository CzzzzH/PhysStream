#!/bin/bash
# Stage-2 (causal, with the online scene memory) inference with a trained checkpoint on 8 GPUs (NUM_GPUS=N bash ...
# for another number), e.g. on the test clips:
#   bash scripts/inference_stage2.sh <stage-2 output_dir>/checkpoint_model_029500/model.pt
CHECKPOINT=${1:?usage: bash scripts/inference_stage2.sh <model.pt> [key=value ...]}
shift
torchrun --standalone --nproc_per_node ${NUM_GPUS:-8} inference_stage2.py checkpoint=$CHECKPOINT "$@"
