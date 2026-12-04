"""FVD: Frechet distance between I3D (Kinetics-400) logits of generated and reference videos; 16 frames evenly
sampled from each video, resized to 224x224 (I3D torchscript of the StyleGAN-V FVD implementation)."""
import glob
import os

import cv2
import numpy as np
import scipy.linalg
import torch

I3D_URL = "https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1"
I3D_PATH = os.path.join(torch.hub.get_dir(), "checkpoints", "i3d_torchscript.pt")


def load_clip(path, n_frames=16, size=224):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    indices = np.linspace(0, len(frames) - 1, n_frames).astype(int)
    clip = np.stack([cv2.resize(frames[i], (size, size)) for i in indices]).astype(np.float32) / 255.0
    return torch.from_numpy(clip).permute(3, 0, 1, 2)  # [C, T, H, W] in [0, 1]


@torch.no_grad()
def i3d_features(model, paths, batch_size=16):
    feats = []
    for i in range(0, len(paths), batch_size):
        batch = torch.stack([load_clip(p) for p in paths[i:i + batch_size]]).cuda()
        feats.append(model(batch, rescale=False, resize=False, return_features=True).cpu().numpy())
    return np.concatenate(feats)


def frechet_distance(a, b):
    mu_a, mu_b = a.mean(axis=0), b.mean(axis=0)
    sigma_a, sigma_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    s, _ = scipy.linalg.sqrtm(np.dot(sigma_a, sigma_b), disp=False)
    return float(np.real(np.square(mu_a - mu_b).sum() + np.trace(sigma_a + sigma_b - s * 2)))


def run(gen_paths, reference):
    """reference: .npy of the I3D features of the reference videos, or a folder of reference videos (*.mkv)."""
    if not os.path.exists(I3D_PATH):
        os.makedirs(os.path.dirname(I3D_PATH), exist_ok=True)
        torch.hub.download_url_to_file(I3D_URL, I3D_PATH)
    model = torch.jit.load(I3D_PATH).eval().cuda()
    ref = np.load(reference) if reference.endswith(".npy") \
        else i3d_features(model, sorted(glob.glob(os.path.join(reference, "*.mkv"))))
    return {"fvd": frechet_distance(i3d_features(model, gen_paths), ref)}
