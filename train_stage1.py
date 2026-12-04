# Adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio), Apache-2.0.
"""Stage 1: bidirectional fine-tuning of Wan2.2-TI2V-5B with the velocity-increment condition.

accelerate launch --config_file configs/accelerate/ddp.yaml --num_processes 8 train_stage1.py   (scripts/train_stage1.sh)
Any entry of the config (default configs/stage1_train.yaml) can be overridden on the command line, e.g.
``max_steps=10 save_every=5``.
"""
import argparse
import glob
import json
import os

import torch
from accelerate import Accelerator
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file
from tqdm import tqdm

from pipelines.bidirectional.dataset import VideoDataset
from pipelines.bidirectional.pipeline import WanVideoPipeline, WanVideoUnit_PromptEmbedder


class TrainingModule(torch.nn.Module):
    """Wraps the pipeline so that DDP sees a single forward pass that returns the loss."""

    def __init__(self, pipe, contexts, config):
        super().__init__()
        self.pipe = pipe
        self.contexts = contexts  # prompt -> umT5 embedding (all prompts are encoded once before training)
        self.config = config

    def forward(self, data):
        inputs_posi = {"prompt": data["prompt"]}
        inputs_shared = {
            "input_video": data["video"], "input_image": data["video"] if self.config.use_cached_latents else data["video"][0],
            "control_video": data["control_video"], "height": self.config.height, "width": self.config.width,
            "num_frames": self.config.num_frames, "seed": None, "rand_device": self.pipe.device, "cfg_scale": 1,
            "tiled": False, "tile_size": None, "tile_stride": None, "use_gradient_checkpointing": True,
        }
        with torch.no_grad():
            for unit in self.pipe.units:
                if isinstance(unit, WanVideoUnit_PromptEmbedder):
                    inputs_posi["context"] = self.contexts[data["prompt"]]
                    continue
                inputs_shared, inputs_posi, _ = self.pipe.unit_runner(unit, self.pipe, inputs_shared, inputs_posi, {})
        return self.pipe.training_loss(dit=self.pipe.dit, **inputs_shared, **inputs_posi)


def build_optimizer(dit, config):
    """Parameters whose name contains a key of ``config.lr`` are trained with that learning rate (most specific key
    first), except those matching ``config.freeze``."""
    lr_map = sorted(config.lr.items(), key=lambda item: -len(item[0]))
    groups = {name: {"params": [], "lr": lr} for name, lr in lr_map}
    for param_name, param in dit.named_parameters():
        match = next((name for name, _ in lr_map if name in param_name), None)
        trainable = match is not None and not any(f in param_name for f in config.freeze)
        param.requires_grad_(trainable)
        if trainable:
            groups[match]["params"].append(param)
    for name, group in groups.items():
        print(f"[optimizer] {name}: lr={group['lr']}, params={sum(p.numel() for p in group['params']) / 1e6:.1f}M")
    optimizer = torch.optim.AdamW([g for g in groups.values() if g["params"]], weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[
        torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-3, total_iters=config.warmup_steps),
        torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)], milestones=[config.warmup_steps])
    return optimizer, scheduler


def save(accelerator, model, optimizer, scheduler, trainable, step, output_dir):
    """step-XXXXX.safetensors: the trained parameters only (convert_stage1.py adds the frozen ones back);
    step-XXXXX_state.pt: optimizer / scheduler state for resuming (only the latest one is kept)."""
    accelerator.wait_for_everyone()
    state_dict = accelerator.get_state_dict(model)
    if accelerator.is_main_process:
        state_dict = {k.removeprefix("pipe.dit."): v.cpu().contiguous() for k, v in state_dict.items()
                      if k.startswith("pipe.dit.") and k.removeprefix("pipe.dit.") in trainable}
        save_file(state_dict, os.path.join(output_dir, f"step-{step}.safetensors"))
        state_path = os.path.join(output_dir, f"step-{step}_state.pt")
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "step": step}, state_path)
        for old_state in glob.glob(os.path.join(output_dir, "step-*_state.pt")):
            if old_state != state_path:
                os.remove(old_state)
    accelerator.wait_for_everyone()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1_train.yaml")
    args, overrides = parser.parse_known_args()
    config = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_cli(overrides))

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    assert config.total_batch_size % world_size == 0, "total_batch_size must be divisible by the number of GPUs"
    accelerator = Accelerator(gradient_accumulation_steps=config.total_batch_size // world_size)

    dataset = VideoDataset(config.data_dir, os.path.join(config.data_dir, config.train_csv),
                           height=config.height, width=config.width, num_frames=config.num_frames,
                           use_cached_latents=config.use_cached_latents)
    pipe = WanVideoPipeline.from_pretrained(config.wan_dir, device="cpu", load_vae=not config.use_cached_latents)
    pipe.scheduler.set_timesteps(1000, training=True)
    pipe.to(accelerator.device)
    # Every prompt of the dataset is encoded once; the text encoder is not needed afterwards.
    with torch.no_grad():
        contexts = {prompt: pipe.prompter.encode_prompt(prompt, device=accelerator.device)
                    for prompt in sorted({row["prompt"] for row in dataset.data})}
    pipe.text_encoder = pipe.prompter.text_encoder = None
    torch.cuda.empty_cache()

    if config.resume_from:
        pipe.dit.load_state_dict(load_file(config.resume_from), strict=False)
    pipe.freeze_except(["dit"])
    optimizer, scheduler = build_optimizer(pipe.dit, config)
    trainable = {name for name, p in pipe.dit.named_parameters() if p.requires_grad}
    model = TrainingModule(pipe, contexts, config)
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=lambda x: x[0],
                                             num_workers=config.num_workers, generator=torch.Generator().manual_seed(233))
    # The scheduler is not passed to Accelerate (which would advance it once per GPU per optimizer step), so the
    # warm-up length is counted in optimizer steps for any number of GPUs.
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    step, skip = 0, 0
    if config.resume_from:
        state = torch.load(config.resume_from.replace(".safetensors", "_state.pt"), map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step = state["step"]
        skip = step * accelerator.gradient_accumulation_steps % len(dataloader)
    os.makedirs(config.output_dir, exist_ok=True)
    pbar = tqdm(initial=step, total=config.max_steps, disable=not accelerator.is_main_process)

    while step < config.max_steps:
        for data in (accelerator.skip_first_batches(dataloader, skip) if skip else dataloader):
            with accelerator.accumulate(model):
                loss = model(data)
                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()
                if not accelerator.sync_gradients:
                    continue
                step += 1
                pbar.update(1)
                loss = accelerator.gather(loss.detach().float()).mean().item()
                if accelerator.is_main_process:
                    with open(os.path.join(config.output_dir, "loss_log.jsonl"), "a") as f:
                        f.write(json.dumps({"step": step, "loss": loss}) + "\n")
                scheduler.step()
                if step % config.save_every == 0 or step == config.max_steps:
                    save(accelerator, model, optimizer, scheduler, trainable, step, config.output_dir)
                if step >= config.max_steps:
                    break
        skip = 0


if __name__ == "__main__":
    main()
