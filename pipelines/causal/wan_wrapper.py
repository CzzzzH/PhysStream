# Adapted from Causal-Forcing (https://github.com/thu-ml/Causal-Forcing), Apache-2.0.
import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file

from libs.wan.causal_model import CausalWanModel
from libs.wan.vae2_2 import _video_vae

# Per-channel latent statistics of the Wan2.2 VAE.
VAE_MEAN = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667
]
VAE_STD = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744
]


class WanDiffusionWrapper(torch.nn.Module):
    """The causal DiT on the [B, F, C, H, W] latent layout used by the trainer and the inference pipeline."""

    def __init__(self):
        super().__init__()
        self.model = CausalWanModel()

    def forward(self, noisy_latents, prompt_embeds, timestep, y, clean_latents=None, kv_cache=None, current_start=0):
        """noisy / clean latents: [B, F, 48, H, W], timestep: [B, F], y: [B, F, 147, H, W] -> flow prediction [B, F, 48, H, W]."""
        flow_pred = self.model(
            noisy_latents.permute(0, 2, 1, 3, 4), t=timestep, context=prompt_embeds, y=y.permute(0, 2, 1, 3, 4),
            clean_x=None if clean_latents is None else clean_latents.permute(0, 2, 1, 3, 4),
            kv_cache=kv_cache, current_start=current_start)
        return flow_pred.permute(0, 2, 1, 3, 4)


def load_generator(path):
    """Load a generator: our released checkpoint (.safetensors), or {"generator": state_dict} saved as .pt
    (the Stage-2 initialization written by convert_stage1.py, or a Stage-2 checkpoint written by train_stage2.py)."""
    with init_empty_weights():
        generator = WanDiffusionWrapper()
    if path.endswith(".safetensors"):
        state_dict = load_file(path)
    else:
        state_dict = torch.load(path, map_location="cpu", weights_only=True)["generator"]
    generator.load_state_dict(state_dict, assign=True)
    return generator


def load_prompt_embeds(path):
    """umT5 embedding of the (single, fixed) training prompt, written by dataset_toolkits/encode_prompt.py."""
    return torch.load(path, map_location="cpu", weights_only=True)["prompt_embeds"]  # [1, 512, 4096]


class WanVAEWrapper(torch.nn.Module):
    """Wan2.2 VAE on the [B, F, C, H, W] latent layout. Pixels are [B, C, T, H, W] in [-1, 1] for encoding;
    decoding returns [B, T, C, H, W] in [-1, 1]. The *_continue variants encode / decode a video chunk by chunk
    (feature caches are carried between calls)."""

    def __init__(self, vae_path):
        super().__init__()
        self.mean = torch.tensor(VAE_MEAN, dtype=torch.float32)
        self.std = torch.tensor(VAE_STD, dtype=torch.float32)
        self.model = _video_vae(pretrained_path=vae_path, z_dim=48, dim=160, dim_mult=[1, 2, 4, 4],
                                temperal_downsample=[False, True, True]).eval().requires_grad_(False)

    def _scale(self, x):
        return [self.mean.to(device=x.device, dtype=x.dtype), 1.0 / self.std.to(device=x.device, dtype=x.dtype)]

    def encode_to_latent(self, pixel):
        output = [self.model.encode(u.unsqueeze(0), self._scale(pixel)).float().squeeze(0) for u in pixel]
        return torch.stack(output, dim=0).permute(0, 2, 1, 3, 4)

    def encode_to_latent_continue(self, pixel, prev_feat_map=None):
        outputs, new_feat_maps = [], []
        for b, u in enumerate(pixel):
            prev = prev_feat_map[b] if prev_feat_map is not None else None
            latent, new_feat = self.model.encode_continue(u.unsqueeze(0), self._scale(pixel), prev_feat_map=prev)
            outputs.append(latent.float().squeeze(0))
            new_feat_maps.append(new_feat)
        return torch.stack(outputs, dim=0).permute(0, 2, 1, 3, 4), new_feat_maps

    def decode_to_pixel(self, latent):
        zs = latent.permute(0, 2, 1, 3, 4)
        output = [self.model.decode(u.unsqueeze(0), self._scale(latent)).float().clamp_(-1, 1).squeeze(0) for u in zs]
        return torch.stack(output, dim=0).permute(0, 2, 1, 3, 4)

    def decode_to_pixel_continue(self, latent, prev_feat_map=None):
        zs = latent.permute(0, 2, 1, 3, 4)
        outputs, new_feat_maps = [], []
        for b, u in enumerate(zs):
            prev = prev_feat_map[b] if prev_feat_map is not None else None
            pixels, new_feat = self.model.decode_continue(u.unsqueeze(0), self._scale(latent), prev_feat_map=prev)
            outputs.append(pixels.float().clamp_(-1, 1).squeeze(0))
            new_feat_maps.append(new_feat)
        return torch.stack(outputs, dim=0).permute(0, 2, 1, 3, 4), new_feat_maps
