# Adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio), Apache-2.0.
import glob
import os

import torch
from tqdm import tqdm

from libs.diffsynth.utils import BasePipeline, PipelineUnit, PipelineUnitRunner
from libs.diffsynth.models import load_state_dict, load_wan_text_encoder, load_wan_vae
from libs.diffsynth.schedulers import FlowMatchScheduler
from libs.diffsynth.prompters import WanPrompter
from .dit import WanModel, sinusoidal_embedding_1d

CONDITION_EMBEDDINGS = ("patch_embedding_cond", "patch_embedding_cond2", "patch_embedding_cond3")


def load_dit(shard_paths, torch_dtype=torch.bfloat16):
    """Build the conditioned DiT and stream the pretrained Wan2.2-TI2V-5B shards into it."""
    dit = WanModel().to(dtype=torch_dtype)
    for shard_path in shard_paths:
        print(f"[DiT] loading {os.path.basename(shard_path)}")
        dit.load_state_dict(load_state_dict(shard_path, torch_dtype=torch_dtype), strict=False)
    # Zero-init all condition branches so the model equals the backbone at the start of training.
    for name in CONDITION_EMBEDDINGS:
        torch.nn.init.zeros_(getattr(dit, name).weight)
        torch.nn.init.zeros_(getattr(dit, name).bias)
    return dit


class WanVideoPipeline(BasePipeline):

    def __init__(self, device="cuda", torch_dtype=torch.bfloat16):
        super().__init__(
            device=device, torch_dtype=torch_dtype,
            height_division_factor=16, width_division_factor=16, time_division_factor=4, time_division_remainder=1
        )
        self.scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.prompter = WanPrompter()
        self.text_encoder = None
        self.dit: WanModel = None
        self.vae = None
        self.in_iteration_models = ("dit",)
        self.unit_runner = PipelineUnitRunner()
        self.units = [
            WanVideoUnit_ShapeChecker(),
            WanVideoUnit_NoiseInitializer(),
            WanVideoUnit_PromptEmbedder(),
            WanVideoUnit_InputVideoEmbedder(),
            WanVideoUnit_ImageEmbedderFused(),
            WanVideoUnit_ControlEmbedder(),
        ]
        self.model_fn = model_fn_wan_video

    @staticmethod
    def from_pretrained(model_dir, torch_dtype=torch.bfloat16, device="cuda", load_vae=True):
        """Load DiT, umT5 text encoder, tokenizer and (optionally) the VAE from a Wan2.2-TI2V-5B folder."""
        pipe = WanVideoPipeline(device=device, torch_dtype=torch_dtype)
        pipe.dit = load_dit(sorted(glob.glob(os.path.join(model_dir, "diffusion_pytorch_model*.safetensors"))), torch_dtype)
        pipe.text_encoder = load_wan_text_encoder(os.path.join(model_dir, "models_t5_umt5-xxl-enc-bf16.pth"), torch_dtype)
        # With cached latents the VAE is never used during training, so we skip it to save memory.
        pipe.vae = load_wan_vae(os.path.join(model_dir, "Wan2.2_VAE.pth"), torch_dtype) if load_vae else None
        pipe.prompter.fetch_models(pipe.text_encoder)
        pipe.prompter.fetch_tokenizer(os.path.join(model_dir, "google", "umt5-xxl"))
        return pipe

    def training_loss(self, **inputs):
        timestep_id = torch.randint(0, self.scheduler.num_train_timesteps, (1,))
        timestep = self.scheduler.timesteps[timestep_id].to(dtype=self.torch_dtype, device=self.device)

        inputs["latents"] = self.scheduler.add_noise(inputs["input_latents"], inputs["noise"], timestep)
        training_target = self.scheduler.training_target(inputs["input_latents"], inputs["noise"], timestep)

        noise_pred = self.model_fn(**inputs, timestep=timestep)
        loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
        return loss * self.scheduler.training_weight(timestep)

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        negative_prompt: str = "",
        input_image=None,           # PIL image or cached latent (.pt path / tensor)
        control_video=None,         # velocity-increment video (list of PIL images) or cached latent
        seed: int = None,
        rand_device: str = "cpu",
        height: int = 480,
        width: int = 832,
        num_frames: int = 49,
        cfg_scale: float = 5.0,
        num_inference_steps: int = 50,
        sigma_shift: float = 5.0,
        tiled: bool = True,
        tile_size: tuple = (30, 52),
        tile_stride: tuple = (15, 26),
        progress_bar_cmd=tqdm,
    ):
        self.scheduler.set_timesteps(num_inference_steps, shift=sigma_shift)

        inputs_posi = {"prompt": prompt}
        inputs_nega = {"negative_prompt": negative_prompt}
        inputs_shared = {
            "input_image": input_image, "input_video": None, "control_video": control_video,
            "seed": seed, "rand_device": rand_device,
            "height": height, "width": width, "num_frames": num_frames, "cfg_scale": cfg_scale,
            "tiled": tiled, "tile_size": tile_size, "tile_stride": tile_stride,
        }
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)

        models = {name: getattr(self, name) for name in self.in_iteration_models}
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            noise_pred_posi = self.model_fn(**models, **inputs_shared, **inputs_posi, timestep=timestep)
            if cfg_scale != 1.0:
                noise_pred_nega = self.model_fn(**models, **inputs_shared, **inputs_nega, timestep=timestep)
                noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
            else:
                noise_pred = noise_pred_posi
            inputs_shared["latents"] = self.scheduler.step(noise_pred, self.scheduler.timesteps[progress_id], inputs_shared["latents"])
            # The first latent frame is the (clean) input image.
            inputs_shared["latents"][:, :, 0:1] = inputs_shared["first_frame_latents"]

        video = self.vae.decode(inputs_shared["latents"], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        return self.vae_output_to_video(video)


class WanVideoUnit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("height", "width", "num_frames"))

    def process(self, pipe: WanVideoPipeline, height, width, num_frames):
        height, width, num_frames = pipe.check_resize_height_width(height, width, num_frames)
        return {"height": height, "width": width, "num_frames": num_frames}


class WanVideoUnit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("height", "width", "num_frames", "seed", "rand_device"))

    def process(self, pipe: WanVideoPipeline, height, width, num_frames, seed, rand_device):
        length = (num_frames - 1) // 4 + 1
        # Wan2.2 VAE: 48 latent channels, 16x spatial compression.
        shape = (1, 48, length, height // 16, width // 16)
        return {"noise": pipe.generate_noise(shape, seed=seed, rand_device=rand_device)}


def _load_cached_latent(pipe, path):
    """Load a cached .pt latent, ensuring shape is [1, C, T, H, W]."""
    latent = torch.load(path, map_location=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
    if latent.dim() == 4:
        latent = latent.unsqueeze(0)
    return latent


def _encode_or_load_cached(pipe, video_or_path, tiled, tile_size, tile_stride):
    """Encode video frames with the VAE, or use a cached latent (.pt path or loaded tensor)."""
    if isinstance(video_or_path, torch.Tensor) and video_or_path.dim() >= 4:
        return video_or_path.to(dtype=pipe.torch_dtype, device=pipe.device)
    if isinstance(video_or_path, str) and video_or_path.endswith(".pt"):
        return _load_cached_latent(pipe, video_or_path)
    pipe.vae.to(device=pipe.device, dtype=pipe.torch_dtype)
    video = pipe.preprocess_video(video_or_path)
    return pipe.vae.encode(video, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)


class WanVideoUnit_InputVideoEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("input_video", "noise", "tiled", "tile_size", "tile_stride"))

    def process(self, pipe: WanVideoPipeline, input_video, noise, tiled, tile_size, tile_stride):
        if input_video is None:  # inference
            return {"latents": noise}
        input_latents = _encode_or_load_cached(pipe, input_video, tiled, tile_size, tile_stride)
        return {"latents": noise, "input_latents": input_latents}


class WanVideoUnit_PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"prompt": "prompt"},
            input_params_nega={"prompt": "negative_prompt"},
        )

    def process(self, pipe: WanVideoPipeline, prompt) -> dict:
        return {"context": pipe.prompter.encode_prompt(prompt, device=pipe.device)}


class WanVideoUnit_ImageEmbedderFused(PipelineUnit):
    """Wan2.2-TI2V-5B image conditioning: the first latent frame is replaced by the input-image latent."""
    def __init__(self):
        super().__init__(input_params=("input_image", "latents", "height", "width", "tiled", "tile_size", "tile_stride"))

    def process(self, pipe: WanVideoPipeline, input_image, latents, height, width, tiled, tile_size, tile_stride):
        if isinstance(input_image, torch.Tensor) and input_image.dim() >= 4:
            z = input_image.to(dtype=pipe.torch_dtype, device=pipe.device)[:, :, 0:1]
        elif isinstance(input_image, str) and input_image.endswith(".pt"):
            z = _load_cached_latent(pipe, input_image)[:, :, 0:1]
        else:
            image = pipe.preprocess_image(input_image.resize((width, height))).transpose(0, 1)
            z = pipe.vae.encode([image], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        latents[:, :, 0:1] = z
        return {"latents": latents, "first_frame_latents": z}


class WanVideoUnit_ControlEmbedder(PipelineUnit):
    """Builds y = [velocity | positional map | tracking map], each as 48 latent + 1 indicator channels.

    Every condition is shifted forward by one latent frame (latent frame t sees the condition of t-1,
    the first slot is zero). Stage 1 only uses the velocity-increment video; the positional/tracking
    slots are zeros (their patch embeddings are zero-initialized and frozen in Stage 1).
    """
    def __init__(self):
        super().__init__(input_params=("control_video", "tiled", "tile_size", "tile_stride", "latents"))

    def process(self, pipe: WanVideoPipeline, control_video, tiled, tile_size, tile_stride, latents):
        target_t = latents.shape[2]
        acc_latents = _encode_or_load_cached(pipe, control_video, tiled, tile_size, tile_stride)
        acc_indicator = torch.ones_like(acc_latents[:, :1])
        acc_latents[:, :, 1:] = acc_latents[:, :, 0:-1].clone()
        acc_latents[:, :, 0] *= 0.0
        acc_indicator[:, :, 0] *= 0.0
        acc_latents, acc_indicator = acc_latents[:, :, :target_t], acc_indicator[:, :, :target_t]
        empty_latents, empty_indicator = torch.zeros_like(acc_latents), torch.zeros_like(acc_indicator)
        y = torch.cat([acc_latents, acc_indicator, empty_latents, empty_indicator, empty_latents, empty_indicator], dim=1)
        return {"y": y}


def model_fn_wan_video(
    dit: WanModel,
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,
    context: torch.Tensor = None,
    y: torch.Tensor = None,
    use_gradient_checkpointing: bool = False,
    **kwargs,
):
    # Per-token timestep: the first (clean image) latent frame gets t=0.
    timestep = torch.concat([
        torch.zeros((1, latents.shape[3] * latents.shape[4] // 4), dtype=latents.dtype, device=latents.device),
        torch.ones((latents.shape[2] - 1, latents.shape[3] * latents.shape[4] // 4), dtype=latents.dtype, device=latents.device) * timestep
    ]).flatten()
    t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).unsqueeze(0))
    t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
    context = dit.text_embedding(context)

    x, (f, h, w) = dit.patchify(latents, y=y)
    freqs = torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
    ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

    for block in dit.blocks:
        if use_gradient_checkpointing:
            x = torch.utils.checkpoint.checkpoint(block, x, context, t_mod, freqs, use_reentrant=False)
        else:
            x = block(x, context, t_mod, freqs)

    x = dit.head(x, t)
    return dit.unpatchify(x, (f, h, w))
