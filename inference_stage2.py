"""Stage 2 inference: frame-by-frame generation with the online memory (DA3 positional maps + SAM2 tracking maps).

torchrun --standalone --nproc_per_node 8 inference_stage2.py checkpoint=<.../model.pt>   (scripts/inference_stage2.sh)
Any entry of the config (default configs/stage2_inference.yaml) can be overridden, e.g. ``csv=... output_dir=...``.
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
from tqdm import tqdm

from libs.diffsynth import VideoData, save_video
from pipelines.causal.dataset import load_video, to_tensor
from pipelines.causal.memory import DA3PositionEstimator, SAM2TrackingEstimator
from pipelines.causal.pipeline import CausalInferencePipeline, shift_condition
from pipelines.causal.wan_wrapper import WanVAEWrapper, load_generator, load_prompt_embeds

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage2_inference.yaml")
    args, overrides = parser.parse_known_args()
    config = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_cli(overrides))

    rank, world_size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}")
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)
    dtype = torch.bfloat16
    height, width = config.height, config.width

    generator = load_generator(config.checkpoint).to(device, dtype)
    vae = WanVAEWrapper(config.vae_path).to(device, dtype)
    prompt_embeds = load_prompt_embeds(os.path.join(config.data_dir, "prompt.pt"))
    da3 = DA3PositionEstimator(config.da3_model, device=device)
    sam2 = SAM2TrackingEstimator(config.sam2_checkpoint, device=device)
    pipeline = CausalInferencePipeline(generator, vae, prompt_embeds, da3, sam2, offload=config.offload)
    # The same noise is used for every sample: drawn on the CPU from config.seed in the Wan layout
    # [1, 48, latent frames, H/16, W/16] and transposed to [1, latent frames, 48, H/16, W/16].
    noise = torch.randn([1, 48, (config.num_frames - 1) // 4 + 1, height // 16, width // 16],
                        generator=torch.Generator().manual_seed(config.seed)).permute(0, 2, 1, 3, 4).to(device, dtype)

    with open(os.path.join(config.data_dir, config.csv)) as f:
        rows = list(csv.DictReader(f))
    for subdir in ("generation", "generation_mkv", "generation_compare"):
        os.makedirs(os.path.join(config.output_dir, subdir), exist_ok=True)

    for idx in tqdm(range(rank, len(rows), world_size), disable=rank != 0):
        row = rows[idx]
        video_path = os.path.join(config.data_dir, row["video"])
        is_image = video_path.lower().endswith(IMAGE_EXTENSIONS)
        if config.use_cached_latents:
            def latent(path):
                return torch.load(os.path.splitext(path)[0] + ".pt", map_location="cpu", weights_only=True)[0].permute(1, 0, 2, 3)[None].to(device, dtype)
            z = latent(video_path)[:, :1]
            acc_latents = latent(os.path.join(config.data_dir, row["control_video"]))
        else:
            first_frame = Image.open(video_path).convert("RGB").resize((width, height)) if is_image \
                else VideoData(video_path, height=height, width=width)[0]
            z = vae.encode_to_latent(to_tensor(first_frame)[None, :, None].to(device, dtype)).to(dtype)
            acc_latents = vae.encode_to_latent(load_video(os.path.join(config.data_dir, row["control_video"]), height, width)[None].to(device, dtype))
        # Only the velocity-increment slot comes from the data; the positional / tracking slots are filled online.
        y = shift_condition(acc_latents.to(dtype))
        y = torch.cat([y, y.new_zeros(*y.shape[:2], 98, *y.shape[3:])], dim=2)
        traj_first_frame = to_tensor(VideoData(os.path.join(config.data_dir, row["control_video3"]), height=height, width=width)[0])[None].to(device, dtype)

        latents = pipeline(noise, z, y, traj_first_frame)

        if config.offload:
            generator.to("cpu")
            torch.cuda.empty_cache()
        video = (vae.decode_to_pixel(latents) * 0.5 + 0.5).clamp(0, 1)
        if config.offload:
            torch.cuda.empty_cache()
            generator.to(device)
        frames = (video[0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)  # [T, H, W, 3]

        save_video(frames, os.path.join(config.output_dir, "generation", f"{idx:05d}.mp4"), fps=25, quality=None, ffmpeg_params=["-crf", "17"])
        save_video(frames, os.path.join(config.output_dir, "generation_mkv", f"{idx:05d}.mkv"), fps=25, ffmpeg_params=["-c:v", "ffv1"])
        # side by side with the ground truth, or with control_vis/ (the kicks) for in-the-wild inputs
        ref_path = os.path.join(config.data_dir, "control_vis", os.path.splitext(os.path.basename(video_path))[0] + ".mp4") \
            if is_image else video_path
        if os.path.exists(ref_path):
            ref = VideoData(ref_path, height=height, width=width)
            compare = [np.concatenate([np.array(ref[i]), frame], axis=1) for i, frame in enumerate(frames[:len(ref)])]
            save_video(compare, os.path.join(config.output_dir, "generation_compare", f"{idx:05d}.mp4"), fps=25, quality=None, ffmpeg_params=["-crf", "17"])


if __name__ == "__main__":
    main()
