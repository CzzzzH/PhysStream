"""Optional: cache the Wan2.2 VAE latents of all videos of a dataset, which makes training much faster
(<data_dir>/<folder>/<id>.mkv -> <id>.pt, [1, 48, 13, 30, 52] float16; used with use_cached_latents=true).

python dataset_toolkits/cache_vae.py <data_dir> <Wan2.2-TI2V-5B dir>/Wan2.2_VAE.pth [shard num_shards]
"""
import glob
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
from libs.diffsynth import VideoData
from libs.diffsynth.models import load_wan_vae

FOLDERS = ("video", "video_acc1", "video_position", "video_traj")
HEIGHT, WIDTH, NUM_FRAMES = 480, 832, 49


def main():
    data_dir, vae_path = sys.argv[1:3]
    shard, num_shards = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    videos = sorted(path for folder in FOLDERS for path in glob.glob(os.path.join(data_dir, folder, "*.mkv")))
    vae = load_wan_vae(vae_path, torch_dtype=torch.bfloat16, device="cuda")
    for path in tqdm(videos[shard::num_shards]):
        frames = VideoData(path, height=HEIGHT, width=WIDTH)
        frames = [frames[i] for i in range(min(NUM_FRAMES, len(frames)))]
        video = torch.stack([torch.from_numpy(np.array(f, dtype=np.float32) / 255.0 * 2.0 - 1.0).permute(2, 0, 1)
                             for f in frames], dim=1)[None].to("cuda", torch.bfloat16)  # [1, 3, T, H, W] in [-1, 1]
        with torch.no_grad():
            latent = vae.encode(video, device="cuda")
        torch.save(latent.cpu().to(torch.float16), os.path.splitext(path)[0] + ".pt")


if __name__ == "__main__":
    main()
