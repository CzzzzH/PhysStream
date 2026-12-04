# Adapted from Causal-Forcing (https://github.com/thu-ml/Causal-Forcing), Apache-2.0.
"""Stage 2: autoregressive (frame-wise causal) fine-tuning of the Stage-1 model with teacher forcing.

accelerate launch --config_file configs/accelerate/zero2.yaml --num_processes 8 train_stage2.py   (scripts/train_stage2.sh)
Any entry of the config (default configs/stage2_train.yaml) can be overridden on the command line, e.g.
``max_steps=10 save_every=5``.
"""
import argparse
import gc
import json
import os
import random
import shutil
from collections import defaultdict

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import gather_object
from omegaconf import OmegaConf
from tqdm import tqdm

from pipelines.causal.dataset import ControlToVideoDataset
from pipelines.causal.pipeline import shift_condition
from pipelines.causal.scheduler import FlowMatchScheduler
from pipelines.causal.wan_wrapper import WanVAEWrapper, load_generator, load_prompt_embeds


def build_optimizer(generator, config):
    """Only parameters whose name contains a key of ``config.lr`` are trained, each group with its own learning rate."""
    lr_map = sorted(config.lr.items(), key=lambda item: -len(item[0]))  # most specific name first
    groups = {name: {"params": [], "lr": lr} for name, lr in lr_map}
    for param_name, param in generator.named_parameters():
        match = next((name for name, _ in lr_map if name in param_name), None)
        param.requires_grad_(match is not None)
        if match is not None:
            groups[match]["params"].append(param)
    for name, group in groups.items():
        print(f"[optimizer] {name}: lr={group['lr']}, params={sum(p.numel() for p in group['params']) / 1e6:.1f}M")
    return torch.optim.AdamW([g for g in groups.values() if g["params"]], betas=(config.beta1, config.beta2),
                             weight_decay=config.weight_decay)


class Trainer:

    def __init__(self, config):
        self.config = config
        self.step = 0
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        world_size = int(os.environ.get("WORLD_SIZE", 1))
        assert config.total_batch_size % world_size == 0, "total_batch_size must be divisible by the number of GPUs"
        grad_accum = config.total_batch_size // world_size
        self.accelerator = Accelerator(gradient_accumulation_steps=grad_accum)
        self.device = self.accelerator.device
        self.is_main = self.accelerator.is_main_process
        set_seed(config.seed + self.accelerator.process_index)

        self.generator = load_generator(config.init_checkpoint)
        self.generator.model.gradient_checkpointing = True
        self.prompt_embeds = load_prompt_embeds(os.path.join(config.data_dir, "prompt.pt")).to(self.device, torch.bfloat16)
        self.scheduler = FlowMatchScheduler(shift=config.timestep_shift, device=self.device)
        # Without cached latents, videos are VAE-encoded on the fly (the VAE is kept outside of DeepSpeed).
        self.vae = None if config.use_cached_latents else WanVAEWrapper(config.vae_path).to(self.device, torch.bfloat16)
        optimizer = build_optimizer(self.generator, config)

        dataset = ControlToVideoDataset(config.data_dir, config.train_csv, config.height, config.width,
                                        use_cached_latents=config.use_cached_latents)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0,
                                                 generator=torch.Generator().manual_seed(233))
        print(f"[data] {len(dataset)} training clips")
        self.generator, self.optimizer, dataloader = self.accelerator.prepare(self.generator, optimizer, dataloader)

        # Layout-independent randomness: noise / timesteps are drawn from one RNG stream per sample position in the
        # global batch ("virtual rank" m * world + rank for micro-batch m, matching Accelerate's round-robin sharding).
        world, rank = self.accelerator.num_processes, self.accelerator.process_index
        self.rng_streams = []
        for m in range(grad_accum):
            torch.manual_seed(config.seed + m * world + rank)
            self.rng_streams.append((torch.get_rng_state(), torch.cuda.get_rng_state()))
        self.stream_index = 0

        resumed_iter = None
        if config.resume_from:
            # Model, optimizer and RNG states; then skip the already-seen batches and restore the RNG state again
            # (skipping consumes randomness).
            self.accelerator.load_state(config.resume_from)
            meta = torch.load(os.path.join(config.resume_from, "meta.pt"), map_location="cpu", weights_only=False)
            self.step = int(meta["step"])
            resumed_iter = iter(self.accelerator.skip_first_batches(dataloader, self.step * grad_accum))
            random.setstate(meta["rng_python"])
            np.random.set_state(meta["rng_numpy"])
            torch.random.set_rng_state(meta["rng_torch"])
            torch.cuda.set_rng_state_all(meta["rng_cuda"])
            self.rng_streams = [meta["rng_streams"][m * world + rank] for m in range(grad_accum)]
            print(f"[resume] step {self.step} from {config.resume_from}")

        def cycle():
            if resumed_iter is not None:
                yield from resumed_iter
            while True:
                yield from dataloader

        self.dataloader = cycle()
        self.accum_loss, self.accum_count = 0.0, 0
        self.prev_checkpoint = None
        os.makedirs(config.output_dir, exist_ok=True)
        self.loss_log = os.path.join(config.output_dir, "loss_log.jsonl")

    def encode(self, batch, key):
        x = batch[key].to(self.device, torch.bfloat16)
        if self.vae is not None:
            with torch.no_grad():
                x = self.vae.encode_to_latent(x)
        return x.to(torch.bfloat16)  # [B, T, C, H, W]

    def train_one_step(self, batch):
        if self.step % 20 == 0:
            torch.cuda.empty_cache()
        clean_latent = self.encode(batch, "video")
        # y = [velocity increment | positional map | tracking map], each shifted by one latent frame.
        y = torch.cat([shift_condition(self.encode(batch, key)) for key in ("control_video", "control_video2", "control_video3")], dim=2)
        batch_size, num_frames = clean_latent.shape[:2]

        noise = torch.randn_like(clean_latent)
        index = torch.randint(0, self.scheduler.num_train_timesteps, [batch_size, num_frames], device=self.device)
        timestep = self.scheduler.timesteps[index].to(dtype=torch.bfloat16)  # independent noise level per frame
        noisy_latent = self.scheduler.add_noise(clean_latent.flatten(0, 1), noise.flatten(0, 1),
                                                timestep.flatten(0, 1)).unflatten(0, (batch_size, num_frames))

        # Teacher forcing: noisy frame t attends to the clean frames < t and to itself.
        flow_pred = self.generator(noisy_latent, self.prompt_embeds.expand(batch_size, -1, -1), timestep, y,
                                   clean_latents=clean_latent)
        frame_loss = torch.nn.functional.mse_loss(flow_pred.float(), (noise - clean_latent).float(),
                                                  reduction='none').mean(dim=(2, 3, 4))
        loss = (frame_loss * self.scheduler.training_weight(timestep).unflatten(0, (batch_size, num_frames))).mean()

        self.accelerator.backward(loss)
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.accum_loss += loss.item()
        self.accum_count += 1
        if not self.accelerator.sync_gradients:
            return

        self.step += 1
        if self.is_main:
            loss_by_t = defaultdict(list)
            for t, l in zip(timestep.flatten().tolist(), frame_loss.flatten().tolist()):
                loss_by_t[f"loss_at_time_{int(t) // 250 * 250}"].append(l)
            entry = {"step": self.step, "loss": self.accum_loss / self.accum_count,
                     **{k: sum(v) / len(v) for k, v in loss_by_t.items()}}
            with open(self.loss_log, "a") as f:
                f.write(json.dumps(entry) + "\n")
        self.accum_loss, self.accum_count = 0.0, 0
        if self.step % 100 == 0:
            gc.collect()

    def save(self):
        """checkpoint_model_XXXXXX/model.pt (weights for inference) + the full training state for resuming;
        the training state of the previous checkpoint is deleted (~60 GB each)."""
        self.accelerator.wait_for_everyone()
        state_dict = self.accelerator.get_state_dict(self.generator)
        gathered = gather_object([self.rng_streams])  # per-rank lists of RNG streams
        rng_streams = {m * len(gathered) + r: s for r, streams in enumerate(gathered) for m, s in enumerate(streams)}
        checkpoint_dir = os.path.join(self.config.output_dir, f"checkpoint_model_{self.step:06d}")
        if self.is_main:
            os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save({"generator": state_dict}, os.path.join(checkpoint_dir, "model.pt"))
            torch.save({"step": self.step, "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
                        "rng_torch": torch.random.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all(),
                        "rng_streams": rng_streams}, os.path.join(checkpoint_dir, "meta.pt"))
        self.accelerator.wait_for_everyone()
        self.accelerator.save_state(checkpoint_dir)
        self.accelerator.wait_for_everyone()
        if self.is_main and self.prev_checkpoint is not None:
            for name in os.listdir(self.prev_checkpoint):
                if name != "model.pt":
                    path = os.path.join(self.prev_checkpoint, name)
                    shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
        self.prev_checkpoint = checkpoint_dir
        print(f"[save] {checkpoint_dir}")

    def train(self):
        pbar = tqdm(initial=self.step, total=self.config.max_steps, disable=not self.is_main, dynamic_ncols=True)
        while self.step < self.config.max_steps:
            batch = next(self.dataloader)
            torch.set_rng_state(self.rng_streams[self.stream_index][0])
            torch.cuda.set_rng_state(self.rng_streams[self.stream_index][1])
            with self.accelerator.accumulate(self.generator):
                self.train_one_step(batch)
            self.rng_streams[self.stream_index] = (torch.get_rng_state(), torch.cuda.get_rng_state())
            self.stream_index = (self.stream_index + 1) % len(self.rng_streams)
            if self.accelerator.sync_gradients:
                if self.step % self.config.save_every == 0:
                    torch.cuda.empty_cache()
                    self.save()
                    torch.cuda.empty_cache()
                self.accelerator.wait_for_everyone()
                pbar.update(1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage2_train.yaml")
    args, overrides = parser.parse_known_args()
    config = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_cli(overrides))
    Trainer(config).train()


if __name__ == "__main__":
    main()
