"""Encode the training prompt (the same for all clips) with umT5 once; Stage 2 loads <data_dir>/prompt.pt instead of
running the 5.7B text encoder.

python dataset_toolkits/encode_prompt.py <data_dir> <Wan2.2-TI2V-5B dir>
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
from dataset_toolkits.make_metadata import PROMPT
from libs.diffsynth.models import load_wan_text_encoder
from libs.diffsynth.prompters import WanPrompter


def main():
    data_dir, wan_dir = sys.argv[1:3]
    prompter = WanPrompter(os.path.join(wan_dir, "google", "umt5-xxl"))
    prompter.fetch_models(load_wan_text_encoder(os.path.join(wan_dir, "models_t5_umt5-xxl-enc-bf16.pth"),
                                                torch_dtype=torch.float32, device="cuda"))
    with torch.no_grad():
        prompt_embeds = prompter.encode_prompt(PROMPT, device="cuda")
    torch.save({"prompt_embeds": prompt_embeds.to(torch.bfloat16).cpu(), "prompt_text": PROMPT},
               os.path.join(data_dir, "prompt.pt"))


if __name__ == "__main__":
    main()
