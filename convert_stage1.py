"""Build the Stage-2 initialization from a Stage-1 checkpoint.

python convert_stage1.py <Wan2.2-TI2V-5B dir> <stage-1 step-XXXXX.safetensors> <output .pt>

Stage-1 checkpoints only store the trained parameters: the frozen ones (text embedding, cross-attention K / V and
K norm) are taken from the pretrained Wan2.2-TI2V-5B weights, and the positional / tracking embeddings (not used in
Stage 1) are zero-initialized.
"""
import glob
import os
import sys

import torch
from safetensors.torch import load_file


def main():
    wan_dir, stage1_checkpoint, output_path = sys.argv[1:4]
    state_dict = {}
    for shard in sorted(glob.glob(os.path.join(wan_dir, "diffusion_pytorch_model*.safetensors"))):
        state_dict.update(load_file(shard))
    state_dict.update(load_file(stage1_checkpoint))
    weight = state_dict["patch_embedding.weight"]  # [3072, 48, 1, 2, 2]
    for name in ("patch_embedding_cond2", "patch_embedding_cond3"):
        state_dict.setdefault(f"{name}.weight", torch.zeros(weight.shape[0], 49, *weight.shape[2:]))
        state_dict.setdefault(f"{name}.bias", torch.zeros(weight.shape[0]))
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    torch.save({"generator": {f"model.{k}": v.to(torch.bfloat16) for k, v in state_dict.items()}}, output_path)
    print(f"saved {len(state_dict)} tensors to {output_path}")


if __name__ == "__main__":
    main()
