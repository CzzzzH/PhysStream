# Adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio), Apache-2.0.
import os
import random

import imageio
import pandas
import torch
import torchvision
from PIL import Image


class VideoDataset(torch.utils.data.Dataset):
    """Rows of a metadata CSV (``video, prompt, control_video, ...``), paths relative to ``base_path``.

    Every media column in ``data_file_keys`` is returned either as a list of PIL frames decoded from the
    video file, or -- with ``use_cached_latents`` -- as the cached VAE latent stored next to it
    (``video/000000.mkv`` -> ``video/000000.pt``, see ``dataset_toolkits/cache_vae.py``).
    """

    def __init__(self, base_path, metadata_path, data_file_keys=("video", "control_video"),
                 height=480, width=832, num_frames=49, use_cached_latents=False, expected_latent_shape=None):
        self.base_path = base_path
        self.data_file_keys = data_file_keys
        self.height, self.width, self.num_frames = height, width, num_frames
        self.use_cached_latents = use_cached_latents
        self.expected_latent_shape = tuple(expected_latent_shape) if expected_latent_shape is not None else None
        metadata = pandas.read_csv(metadata_path)
        self.data = [metadata.iloc[i].to_dict() for i in range(len(metadata))]

    def crop_and_resize(self, image):
        scale = max(self.width / image.width, self.height / image.height)
        image = torchvision.transforms.functional.resize(
            image, (round(image.height * scale), round(image.width * scale)),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR)
        return torchvision.transforms.functional.center_crop(image, (self.height, self.width))

    def load_video(self, path):
        reader = imageio.get_reader(path)
        num_frames = min(self.num_frames, int(reader.count_frames()))
        while num_frames > 1 and num_frames % 4 != 1:
            num_frames -= 1
        frames = [self.crop_and_resize(Image.fromarray(reader.get_data(i))) for i in range(num_frames)]
        reader.close()
        return frames

    def load_latent(self, path):
        latent = torch.load(os.path.splitext(path)[0] + ".pt", map_location="cpu", weights_only=False)
        if self.expected_latent_shape is not None and tuple(latent.shape) != self.expected_latent_shape:
            raise ValueError(f"Expected latent shape {self.expected_latent_shape}, got {tuple(latent.shape)}: {path}")
        return latent

    def __getitem__(self, data_id, _retry=0):
        try:
            data = self.data[data_id % len(self.data)].copy()
            for key in self.data_file_keys:
                path = os.path.join(self.base_path, data[key])
                data[key] = self.load_latent(path) if self.use_cached_latents else self.load_video(path)
            return data
        except Exception as e:
            if _retry >= 3:
                raise
            print(f"[VideoDataset] skipping data_id={data_id}: {e}")
            # Deterministic fallback, seeded by (data_id, _retry), so resumed runs pick the same sample.
            rng = random.Random((data_id, _retry))
            return self.__getitem__(rng.randrange(len(self)), _retry=_retry + 1)

    def __len__(self):
        return len(self.data)
