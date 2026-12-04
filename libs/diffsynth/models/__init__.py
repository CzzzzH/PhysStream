import torch
from .utils import load_state_dict, init_weights_on_device
from .wan_video_text_encoder import WanTextEncoder
from .wan_video_vae import WanVideoVAE38


def _load_from_single_file(model_class, state_dict, torch_dtype, device):
    # Same procedure as DiffSynth-Studio's ModelManager (load_model_from_single_file).
    with init_weights_on_device():
        model = model_class()
    model = model.eval()
    model.load_state_dict(state_dict, assign=True)
    return model.to(dtype=torch_dtype, device=device)


def load_wan_text_encoder(path, torch_dtype=torch.bfloat16, device="cpu"):
    """umT5-XXL encoder of Wan (models_t5_umt5-xxl-enc-bf16.pth)."""
    return _load_from_single_file(WanTextEncoder, load_state_dict(path), torch_dtype, device)


def load_wan_vae(path, torch_dtype=torch.bfloat16, device="cpu"):
    """Wan2.2 VAE (Wan2.2_VAE.pth): 48 latent channels, 16x spatial / 4x temporal compression."""
    state_dict = load_state_dict(path)
    state_dict = state_dict.get("model_state", state_dict)
    state_dict = {"model." + name: param for name, param in state_dict.items()}
    return _load_from_single_file(WanVideoVAE38, state_dict, torch_dtype, device)
