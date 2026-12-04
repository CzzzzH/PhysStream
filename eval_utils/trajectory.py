"""Trajectory accuracy with CoTracker3: 32 query points are sampled on every object in frame 0 and tracked in both
the ground-truth and the generated video. Only the objects that move in the ground truth are scored, from the frame
they start moving; objects are weighted by their number of valid (visible in the ground truth) points.

  traj_ade         mean pixel distance between generated and ground-truth tracks
  traj_ade_median  per-object median distance
  failure_rate     fraction of points that are lost or more than 30 px away from the ground truth

The ground-truth tracks are computed once and cached, so every method is compared with the same ground truth.
"""
import os

import numpy as np
import torch

from .data import read_frames, read_traj_masks

N_PER_OBJECT = 32
FAIL_THRESHOLD = 30.0  # px
MOTION_THRESHOLD, MOTION_LOOKAHEAD = 10.0, 5  # an object starts moving when its points move > 10 px within 5 frames


def sample_query_points(mask0, object_ids, seed):
    rng = np.random.default_rng(seed)
    points, labels = [], []
    for oid in object_ids:
        ys, xs = np.where(mask0 == oid)
        if len(ys) == 0:
            continue
        sel = np.arange(len(ys)) if len(ys) <= N_PER_OBJECT else rng.choice(len(ys), size=N_PER_OBJECT, replace=False)
        points += [(float(xs[i]), float(ys[i])) for i in sel]
        labels += [oid] * len(sel)
    return np.array(points, dtype=np.float32), np.array(labels, dtype=np.int32)


@torch.no_grad()
def track(model, frames, queries):
    """frames: list of [H, W, 3] uint8; queries: [N, 2] (x, y) at frame 0 -> tracks [T, N, 2], visibility [T, N]."""
    video = torch.from_numpy(np.stack(frames).astype(np.float32)).permute(0, 3, 1, 2)[None].cuda()
    q = torch.from_numpy(np.concatenate([np.zeros((len(queries), 1), np.float32), queries], axis=1))[None].cuda()
    tracks, visibility = model(video, queries=q)
    return tracks[0].cpu().numpy(), visibility[0].cpu().numpy().astype(bool)


def hold_invisible(tracks, vis):
    """Invisible frames keep the last visible position."""
    out = tracks.copy()
    for n in range(vis.shape[1]):
        last = out[0, n].copy()
        for t in range(vis.shape[0]):
            if vis[t, n]:
                last = out[t, n].copy()
            else:
                out[t, n] = last
    return out


def first_moving_frame(tracks_obj):
    T = tracks_obj.shape[0]
    for t in range(T - MOTION_LOOKAHEAD):
        if np.sqrt(((tracks_obj[t + MOTION_LOOKAHEAD] - tracks_obj[t]) ** 2).sum(-1)).mean() > MOTION_THRESHOLD:
            return t
    return T


def trajectory_errors(tracks_pred, tracks_gt, vis_gt, vis_pred, labels):
    err = np.sqrt(((hold_invisible(tracks_pred, vis_pred) - tracks_gt) ** 2).sum(-1))
    per_object = []
    for oid in sorted(set(labels.tolist())):
        idx = np.where(labels == oid)[0]
        start = first_moving_frame(tracks_gt[:, idx])
        if start >= tracks_gt.shape[0]:
            continue
        e, vg, vp = err[start:, idx], vis_gt[start:, idx], vis_pred[start:, idx]
        n_valid = int(vg.sum())
        if n_valid == 0:
            continue
        failed = (vg & ~vp) | (vg & (e > FAIL_THRESHOLD))
        per_object.append((e[vg].mean(), np.median(e[vg]), failed[vg].sum() / n_valid, n_valid))
    if not per_object:
        return None
    w = np.array([o[3] for o in per_object], dtype=np.float64)
    return {key: float(np.dot([o[i] for o in per_object], w) / w.sum())
            for i, key in enumerate(("traj_ade", "traj_ade_median", "failure_rate"))}


def ground_truth_tracks(model, gt_path, traj_path, idx):
    """Query points (on every object of the tracking video, seeded by the row index) and their ground-truth tracks."""
    masks, object_ids = read_traj_masks(traj_path)
    queries, labels = sample_query_points(masks[0], object_ids, seed=idx)
    if len(queries) < 2:
        return None
    gt_frames = read_frames(gt_path)
    tracks, vis = track(model, gt_frames[:min(len(gt_frames), 49, masks.shape[0])], queries)
    return {"queries": queries, "labels": labels, "tracks": tracks, "vis": vis}


def run(pairs, cache_dir):
    """pairs: list of (row index, generated video, ground-truth video, ground-truth tracking video);
    ground-truth tracks are cached as cache_dir/{row:05d}_{clip}.npz."""
    model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").cuda().eval()
    os.makedirs(cache_dir, exist_ok=True)
    results = []
    for idx, gen_path, gt_path, traj_path in pairs:
        cache = os.path.join(cache_dir, f"{idx:05d}_{os.path.splitext(os.path.basename(gt_path))[0]}.npz")
        if not os.path.exists(cache):
            gt = ground_truth_tracks(model, gt_path, traj_path, idx)
            if gt is None:
                continue
            np.savez_compressed(cache, **gt)
        gt = dict(np.load(cache))
        gen_frames = read_frames(gen_path)
        T = min(len(gen_frames), gt["tracks"].shape[0])
        tracks_pred, vis_pred = track(model, gen_frames[:T], gt["queries"])
        res = trajectory_errors(tracks_pred, gt["tracks"][:T], gt["vis"][:T], vis_pred, gt["labels"])
        if res is not None:
            results.append(res)
    return {key: float(np.mean([r[key] for r in results])) for key in ("traj_ade", "traj_ade_median", "failure_rate")}
