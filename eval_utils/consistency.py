"""Scene consistency (adapted from VBench++ subject consistency, on full frames) and object consistency (the same
score on crops of every moving object, tracked with SAM 2 in the generated video from its ground-truth frame-0 mask).
Both use DINO ViT-B/16 features: score = 0.4 * mean sim(frame, frame 0) + 0.3 * mean sim(frame, previous frame)
+ 0.3 * min sim(frame, previous frame)."""
import os
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .data import read_frames, read_traj_masks

MOTION_THRESHOLD = 5.0                            # px of ground-truth centroid motion for an object to count as moving
MIN_MASK_AREA, CROP_PAD, EDGE_MARGIN = 200, 8, 5  # an object crop is used while the object is fully inside the frame
TRANSFORM = transforms.Compose([transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor(),
                                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


@torch.no_grad()
def consistency_score(dino, images):
    feats = F.normalize(dino(torch.stack([TRANSFORM(im) for im in images]).cuda()), dim=-1)
    sim_ref = (feats * feats[0]).sum(dim=-1).clamp(min=0).cpu().numpy()
    sim_prev = (feats[1:] * feats[:-1]).sum(dim=-1).clamp(min=0).cpu().numpy()
    return 0.4 * float(sim_ref.mean()) + 0.3 * float(sim_prev.mean()) + 0.3 * float(sim_prev.min())


def moving_object_seeds(masks):
    """{object id: frame-0 mask} of the ground-truth objects whose mask centroid moves >= MOTION_THRESHOLD px."""
    seeds = {}
    for oid in sorted(set(np.unique(masks).tolist()) - {0}):
        centroids = [(xs.mean(), ys.mean()) for ys, xs in (np.where(m == oid) for m in masks) if len(xs)]
        first_mask = next(m == oid for m in masks if (m == oid).any())
        if np.hypot(centroids[0][0] - centroids[-1][0], centroids[0][1] - centroids[-1][1]) >= MOTION_THRESHOLD:
            seeds[oid] = first_mask
    return seeds


def track_sam2(predictor, frames, seeds):
    """SAM 2 video tracking from frame-0 masks -> {object id: [T, H, W] bool}."""
    out = {oid: np.zeros((len(frames), *frames[0].shape[:2]), dtype=bool) for oid in seeds}
    with tempfile.TemporaryDirectory() as tmpdir:
        for t, frame in enumerate(frames):
            Image.fromarray(frame).save(os.path.join(tmpdir, f"{t:05d}.jpg"))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = predictor.init_state(video_path=tmpdir, offload_video_to_cpu=True)
            predictor.reset_state(state)
            for oid, mask in seeds.items():
                predictor.add_new_mask(inference_state=state, frame_idx=0, obj_id=oid, mask=mask.astype(np.float32))
            for t, obj_ids, logits in predictor.propagate_in_video(state):
                for i, oid in enumerate(obj_ids):
                    out[oid][t] = (logits[i, 0] > 0.0).cpu().numpy()
    return out


def object_crops(frames, masks):
    """Crops of the first contiguous run of frames where the object is fully inside the frame."""
    H, W = frames[0].shape[:2]
    crops = []
    for frame, m in zip(frames, masks):
        inside = m.sum() >= MIN_MASK_AREA and not (m[:EDGE_MARGIN].any() or m[-EDGE_MARGIN:].any()
                                                   or m[:, :EDGE_MARGIN].any() or m[:, -EDGE_MARGIN:].any())
        if not inside:
            if crops:
                break
            continue
        ys, xs = np.where(m)
        y1, y2 = max(0, ys.min() - CROP_PAD), min(H - 1, ys.max() + CROP_PAD)
        x1, x2 = max(0, xs.min() - CROP_PAD), min(W - 1, xs.max() + CROP_PAD)
        crops.append(frame[y1:y2 + 1, x1:x2 + 1])
    return crops


def run(samples, sam2_checkpoint, sam2_config="configs/sam2.1/sam2.1_hiera_l.yaml"):
    """samples: list of (generated video, ground-truth tracking video); sam2_config is a config name of the sam2
    package (not a file of this repository)."""
    from sam2.build_sam import build_sam2_video_predictor
    dino = torch.hub.load("facebookresearch/dino:main", "dino_vitb16").cuda().eval()
    predictor = build_sam2_video_predictor(sam2_config, sam2_checkpoint, device="cuda")
    scene, objects = [], []
    for gen_path, traj_path in samples:
        frames = read_frames(gen_path)
        scene.append(consistency_score(dino, frames))
        seeds = moving_object_seeds(read_traj_masks(traj_path)[0])
        if not seeds:
            continue
        per_object = [consistency_score(dino, crops) for crops in
                      (object_crops(frames, m) for m in track_sam2(predictor, frames, seeds).values())
                      if len(crops) >= 2]
        if per_object:
            objects.append(np.mean(per_object))
    return {"scene_consistency": float(np.mean(scene)), "object_consistency": float(np.mean(objects))}
