# Adapted from Causal-Forcing (https://github.com/thu-ml/Causal-Forcing), Apache-2.0.
import torch
from tqdm import tqdm

from libs.wan.fm_solvers_unipc import FlowUniPCMultistepScheduler

# Channel layout of y: [velocity increment (48) + indicator | positional map (48) + indicator | tracking map (48) + indicator].
POS_SLICE, POS_INDICATOR = slice(49, 97), slice(97, 98)
TRAJ_SLICE, TRAJ_INDICATOR = slice(98, 146), slice(146, 147)


def shift_condition(latents):
    """[B, T, C, H, W] condition latents -> [B, T, C + 1, H, W]: latent frame t receives the condition of frame t - 1
    (frame 0 receives zeros); the extra channel indicates whether a condition is present."""
    shifted = torch.zeros_like(latents)
    shifted[:, 1:] = latents[:, :-1]
    indicator = torch.ones_like(latents[:, :, :1])
    indicator[:, 0] = 0
    return torch.cat([shifted, indicator], dim=2)


class CausalInferencePipeline:
    """Frame-by-frame generation with a KV cache. Latent frame 0 is the encoded input image; every following latent
    frame is denoised with 50 UniPC steps, conditioned on the velocity increment and on the positional / tracking
    maps estimated online from the frames generated so far (the memory). After a frame is done, its clean latent is
    written into the KV cache with timestep 0."""

    def __init__(self, generator, vae, prompt_embeds, da3, sam2, num_inference_steps=50, shift=5.0,
                 frame_seqlen=390, offload=True):
        self.generator, self.vae, self.prompt_embeds = generator, vae, prompt_embeds
        self.da3, self.sam2 = da3, sam2
        self.num_inference_steps, self.shift = num_inference_steps, shift
        self.frame_seqlen = frame_seqlen
        self.offload = offload  # move the DiT to CPU while DA3 / SAM2 run (needed on 48 GB GPUs)
        self.kv_cache = None

    def init_kv_cache(self, num_frames, device, dtype):
        model = self.generator.model
        num_heads = model.blocks[0].self_attn.num_heads
        shape = [1, self.frame_seqlen * max(num_frames, 50), num_heads, model.dim // num_heads]
        self.kv_cache = [{"k": torch.zeros(shape, dtype=dtype, device=device),
                          "v": torch.zeros(shape, dtype=dtype, device=device)} for _ in model.blocks]

    @torch.no_grad()
    def __call__(self, noise, z, y, traj_first_frame):
        """
        noise: [1, T, 48, h, w]; z: latent of the input image [1, 1, 48, h, w];
        y: shifted velocity-increment condition [1, T, 147, h, w] (positional / tracking slots are filled online);
        traj_first_frame: first frame of the tracking video [1, 3, H, W] in [-1, 1] (object masks for SAM 2).
        Returns the generated latents [1, T, 48, h, w].
        """
        num_frames = noise.shape[1]
        if self.kv_cache is None:
            self.init_kv_cache(num_frames, noise.device, noise.dtype)
        self.da3.reset()
        self.sam2.reset()
        decode_cache = pos_encode_cache = traj_encode_cache = None
        pos_latent = traj_latent = None
        prompt_embeds = self.prompt_embeds.to(noise.device, noise.dtype)
        output = torch.zeros_like(noise)

        for t in tqdm(range(num_frames), desc="frames", leave=False, dynamic_ncols=True):
            y_t = y[:, t:t + 1].clone()
            if t == 0:
                latents = z  # the input image, kept clean
            else:
                y_t[:, :, POS_SLICE], y_t[:, :, POS_INDICATOR] = pos_latent, 1.0
                y_t[:, :, TRAJ_SLICE], y_t[:, :, TRAJ_INDICATOR] = traj_latent, 1.0
                latents = noise[:, t:t + 1].clone()
                scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
                scheduler.set_timesteps(self.num_inference_steps, device=noise.device, shift=self.shift)
                for timestep in scheduler.timesteps:
                    flow_pred = self.generator(latents, prompt_embeds, timestep * torch.ones([1, 1], device=noise.device),
                                               y_t, kv_cache=self.kv_cache, current_start=t * self.frame_seqlen)
                    latents = scheduler.step(flow_pred, timestep, latents, return_dict=False)[0]
            output[:, t:t + 1] = latents

            # Memory: decode the new frame(s) (1 pixel frame for t = 0, then 4 per latent frame), estimate the
            # positional / tracking maps of these frames and encode them; they condition latent frame t + 1.
            if self.offload:
                self.generator.to("cpu")
                torch.cuda.empty_cache()
            pixels, decode_cache = self.vae.decode_to_pixel_continue(latents, prev_feat_map=decode_cache)
            pixels = (pixels * 0.5 + 0.5).clamp(0, 1)[0]  # [T_new, 3, H, W]
            traj_map = self.sam2(pixels, traj_first_frame[0]).to(latents.dtype)
            traj_latent, traj_encode_cache = self.vae.encode_to_latent_continue(traj_map[None], prev_feat_map=traj_encode_cache)
            pos_map = self.da3(pixels).to(latents.dtype)
            pos_latent, pos_encode_cache = self.vae.encode_to_latent_continue(pos_map[None], prev_feat_map=pos_encode_cache)
            if self.offload:
                torch.cuda.empty_cache()
                self.generator.to(noise.device)

            # Write the clean frame into the KV cache.
            self.generator(latents, prompt_embeds, torch.zeros([1, 1], device=noise.device), y_t,
                           kv_cache=self.kv_cache, current_start=t * self.frame_seqlen)
        return output
