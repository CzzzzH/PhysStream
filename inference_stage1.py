"""Stage 1 inference: the bidirectional model conditioned on the velocity increment only.

torchrun --standalone --nproc_per_node 8 inference_stage1.py checkpoint=<step-30000.safetensors>   (scripts/inference_stage1.sh)
Any entry of the config (default configs/stage1_inference.yaml) can be overridden, e.g. ``csv=... output_dir=...``.
Rows of ``data_dir/csv`` are split over the GPUs; results are written as ``output_dir/generation/{row:05d}.mp4`` (used by
the evaluation), ``generation_mkv/{row:05d}.mkv`` (lossless) and ``generation_compare/`` (next to the ground truth,
or to ``control_vis/`` for in-the-wild inputs).
The ``video`` column is either the ground-truth video (its first frame is the input image) or an image file
(in-the-wild inputs).
"""
import argparse
import csv
import os

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from safetensors.torch import load_file
from tqdm import tqdm

from libs.diffsynth import VideoData, save_video
from pipelines.bidirectional.pipeline import WanVideoPipeline

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1_inference.yaml")
    args, overrides = parser.parse_known_args()
    config = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_cli(overrides))

    rank, world_size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
    torch.cuda.set_device(device)
    height, width, num_frames = config.height, config.width, config.num_frames

    pipe = WanVideoPipeline.from_pretrained(config.wan_dir, device=device)
    pipe.dit.load_state_dict(load_file(config.checkpoint), strict=False)
    pipe.to(device)

    with open(os.path.join(config.data_dir, config.csv)) as f:
        rows = list(csv.DictReader(f))
    for subdir in ("generation", "generation_mkv", "generation_compare"):
        os.makedirs(os.path.join(config.output_dir, subdir), exist_ok=True)

    for idx in tqdm(range(rank, len(rows), world_size), disable=rank != 0):
        row = rows[idx]
        video_path = os.path.join(config.data_dir, row["video"])
        control_path = os.path.join(config.data_dir, row["control_video"])
        is_image = video_path.lower().endswith(IMAGE_EXTENSIONS)
        if is_image:
            input_image = Image.open(video_path).convert("RGB").resize((width, height))
        elif config.use_cached_latents:
            input_image = os.path.splitext(video_path)[0] + ".pt"
        else:
            input_image = VideoData(video_path, height=height, width=width)[0]
        if config.use_cached_latents:
            control_video = os.path.splitext(control_path)[0] + ".pt"
        else:
            control = VideoData(control_path, height=height, width=width)
            control_video = [control[i] for i in range(num_frames)]

        video = pipe(prompt=row["prompt"], negative_prompt="", input_image=input_image, control_video=control_video,
                     seed=config.seed, height=height, width=width, num_frames=num_frames, cfg_scale=config.cfg_scale,
                     num_inference_steps=config.num_inference_steps, tiled=True)

        save_video(video, os.path.join(config.output_dir, "generation", f"{idx:05d}.mp4"), fps=25, quality=10)
        save_video(video, os.path.join(config.output_dir, "generation_mkv", f"{idx:05d}.mkv"), fps=25, ffmpeg_params=["-c:v", "ffv1"])
        # side by side with the ground truth, or with control_vis/ (the kicks) for in-the-wild inputs
        ref_path = os.path.join(config.data_dir, "control_vis", os.path.splitext(os.path.basename(video_path))[0] + ".mp4") \
            if is_image else video_path
        if os.path.exists(ref_path):
            ref = VideoData(ref_path, height=height, width=width)
            compare = [np.concatenate([np.array(ref[i]), np.array(frame)], axis=1) for i, frame in enumerate(video[:len(ref)])]
            save_video(compare, os.path.join(config.output_dir, "generation_compare", f"{idx:05d}.mp4"), fps=25, quality=10)


if __name__ == "__main__":
    main()
