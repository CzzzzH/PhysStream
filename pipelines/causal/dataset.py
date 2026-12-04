import csv
import os
import random

import numpy as np
import torch

from libs.diffsynth import VideoData

# Metadata columns -> roles: target video, velocity increment (cond 1), positional map (cond 2), tracking map (cond 3).
KEYS = ("video", "control_video", "control_video2", "control_video3")


def to_tensor(image):
    """PIL image -> [C, H, W] float tensor in [-1, 1]."""
    return (torch.from_numpy(np.array(image, dtype=np.float32)) * (2 / 255) - 1).permute(2, 0, 1)


def load_video(path, height=480, width=832):
    """Video file -> [C, T, H, W] float tensor in [-1, 1]."""
    return torch.stack([to_tensor(frame) for frame in VideoData(path, height=height, width=width)], dim=1)


class ControlToVideoDataset(torch.utils.data.Dataset):
    """Rows of ``data_dir/csv_name`` (paths relative to ``data_dir``).

    Each item maps every key in ``KEYS`` to either the cached VAE latent next to the video
    (``video/000000.mkv`` -> ``video/000000.pt`` written by ``dataset_toolkits/cache_vae.py``, returned as
    [T, C, H, W]) or the decoded video ([C, T, H, W] in [-1, 1]).
    """

    def __init__(self, data_dir, csv_name, height=480, width=832, use_cached_latents=False):
        self.data_dir = data_dir
        self.height, self.width = height, width
        self.use_cached_latents = use_cached_latents
        with open(os.path.join(data_dir, csv_name)) as f:
            self.rows = list(csv.DictReader(f))

    def __len__(self):
        return len(self.rows)

    def load(self, path):
        if self.use_cached_latents:
            latent = torch.load(os.path.splitext(path)[0] + ".pt", map_location="cpu", weights_only=True)
            return latent[0].permute(1, 0, 2, 3)  # [1, C, T, H, W] -> [T, C, H, W]
        return load_video(path, self.height, self.width)

    def __getitem__(self, idx):
        try:
            item = {key: self.load(os.path.join(self.data_dir, self.rows[idx][key])) for key in KEYS}
        except Exception as e:
            print(f"[dataset] failed to load row {idx}: {e}")
            return self.__getitem__(random.randint(0, len(self) - 1))
        item["idx"] = idx
        return item
