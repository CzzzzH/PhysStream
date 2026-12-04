"""Photometric consistency of WorldScore: forward-backward optical-flow error (RAFT-Large) between consecutive
generated frames, mapped to [0, 100] with WorldScore's normalization (100 = perfectly consistent)."""
import numpy as np
import torch
import torch.nn.functional as F

from .data import read_frames

AEPE_MAX = 1.1920  # WorldScore: empirical maximum of the error
BORDER = 15        # px ignored at the image border


@torch.no_grad()
def forward_backward_error(raft, preprocess, frames):
    errors = []
    for a, b in zip(frames[:-1], frames[1:]):
        img1, img2 = preprocess(*(torch.from_numpy(x).permute(2, 0, 1)[None].contiguous().cuda() for x in (a, b)))
        flow_fw, flow_bw = raft(img1, img2)[-1], raft(img2, img1)[-1]
        H, W = flow_fw.shape[2:]
        grid_y, grid_x = torch.meshgrid(torch.arange(H, device="cuda", dtype=torch.float32),
                                        torch.arange(W, device="cuda", dtype=torch.float32), indexing="ij")
        coords = torch.stack([2.0 * (grid_x + flow_fw[0, 0]) / (W - 1) - 1.0,
                              2.0 * (grid_y + flow_fw[0, 1]) / (H - 1) - 1.0], dim=-1)[None]
        flow_bw_warped = F.grid_sample(flow_bw, coords, mode='bilinear', align_corners=True)
        epe = torch.sqrt((flow_fw[0, 0] + flow_bw_warped[0, 0]) ** 2 + (flow_fw[0, 1] + flow_bw_warped[0, 1]) ** 2)
        errors.append(epe[BORDER:-BORDER, BORDER:-BORDER].mean().item())
    return float(np.mean(errors))


def run(gen_paths):
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    weights = Raft_Large_Weights.DEFAULT
    raft = raft_large(weights=weights).cuda().eval()
    scores = []
    for path in gen_paths:
        aepe = forward_backward_error(raft, weights.transforms(), read_frames(path, max_frames=49))
        scores.append(100.0 * (1 - min(max(aepe, 0.0), AEPE_MAX) / AEPE_MAX))
    return {"photometric_consistency": float(np.mean(scores))}
