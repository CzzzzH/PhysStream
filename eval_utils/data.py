import csv
import os
import re

import cv2
import numpy as np

from pipelines.utils.tracking import TRAJ_PALETTE


def read_rows(data_dir, csv_name):
    with open(os.path.join(data_dir, csv_name)) as f:
        return list(csv.DictReader(f))


def generated_videos(gen_dir):
    """{row index: path} of <gen_dir>/generation/{row:05d}.mp4."""
    folder = os.path.join(gen_dir, "generation")
    return {int(m.group(1)): os.path.join(folder, f)
            for f in sorted(os.listdir(folder)) if (m := re.fullmatch(r"(\d{5})\.mp4", f))}


def read_frames(path, height=480, width=832, max_frames=None):
    """Video -> list of [H, W, 3] uint8 RGB frames (resized with INTER_AREA if needed)."""
    cap = cv2.VideoCapture(path)
    frames = []
    while max_frames is None or len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def read_traj_masks(path, height=480, width=832, tol=5):
    """Ground-truth tracking video -> per-frame object ids [T, H, W] (palette color k -> k + 1) and the ids present."""
    cap = cv2.VideoCapture(path)
    frames, used = [], set()
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        if bgr.shape[:2] != (height, width):
            bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_NEAREST)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.int16)
        out = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for k, color in enumerate(TRAJ_PALETTE):
            mask = np.abs(rgb - np.array(color, dtype=np.int16)).max(axis=-1) < tol
            if mask.any():
                out[mask & (out == 0)] = k + 1
                used.add(k + 1)
        frames.append(out)
    cap.release()
    return np.stack(frames), sorted(used)
