"""Turn in-the-wild cases (<cases_dir>/<name>/{input.png, mask.png, kicks.json}) into an inference dataset:

    input_image/<name>.png       first frame
    video_acc1/<name>.mkv        velocity increments painted on the frame-0 object masks (same encoding as SAGE)
    video_traj/<name>.mkv        frame-0 object masks in palette colors (seeds the SAM 2 tracking memory)
    control_vis/<name>.mp4       kick arrows on the image, for viewing
    kick_spec/<name>.json        objects and kicks (for the MLLM evaluation)
    metadata_control_test.csv

python dataset_toolkits/in_the_wild/make_conditions.py <cases_dir> <out_dir>
"""
import csv
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root
from dataset_toolkits.make_metadata import PROMPT
from pipelines.utils.tracking import TRAJ_PALETTE
from pipelines.utils.visualization import render_control_vis

IMG_W, IMG_H, NUM_FRAMES, FPS = 832, 480, 49, 16
VELOCITY_RANGE = 2.6  # normalization of the velocity maps, as in the SAGE data


def render_acc1(mask0, kicks):
    """Gray (128) frames; on a kick frame, v_cam / VELOCITY_RANGE is painted on the kicked objects' frame-0 masks.
    Like the SAGE renderer, the background of kick frames becomes 127 (uint8 truncation of 0.5 * 255)."""
    frames = []
    for j in range(NUM_FRAMES):
        kicks_here = [k for k in kicks if int(k["frame"]) == j]
        if not kicks_here:
            frames.append(np.full((IMG_H, IMG_W, 3), 128, dtype=np.uint8))
            continue
        vel_map = np.zeros((IMG_H, IMG_W, 3), dtype=np.float64)
        for k in kicks_here:
            v = np.clip(np.asarray(k["v_cam"], dtype=np.float64) / VELOCITY_RANGE, -1, 1)
            vel_map += (mask0 == int(k["object_id"]))[..., np.newaxis].astype(np.float64) * v
        frames.append((np.clip(vel_map * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8))
    return frames


def render_traj(mask0):
    """Static tracking map: every object of the frame-0 mask in a (seeded, permuted) palette color."""
    perm = np.random.default_rng(0).permutation(len(TRAJ_PALETTE))
    img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    for oid in range(1, int(mask0.max()) + 1):
        img[mask0 == oid] = TRAJ_PALETTE[int(perm[(oid - 1) % len(TRAJ_PALETTE)])]
    return [img] * NUM_FRAMES


def write_video(frames, path, lossless):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    codec = ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "rgb24"] if lossless else \
        ["-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{IMG_W}x{IMG_H}",
                    "-framerate", str(FPS), "-i", "pipe:0", *codec, path],
                   input=np.stack(frames).tobytes(), check=True)


def main():
    cases_dir, out_dir = sys.argv[1:3]
    rows = []
    for name in sorted(os.listdir(cases_dir)):
        case = os.path.join(cases_dir, name)
        image = Image.open(os.path.join(case, "input.png")).convert("RGB").resize((IMG_W, IMG_H))
        mask0 = np.array(Image.open(os.path.join(case, "mask.png")))
        with open(os.path.join(case, "kicks.json")) as f:
            spec = json.load(f)
        for folder in ("input_image", "kick_spec"):
            os.makedirs(os.path.join(out_dir, folder), exist_ok=True)
        image.save(os.path.join(out_dir, "input_image", f"{name}.png"))
        with open(os.path.join(out_dir, "kick_spec", f"{name}.json"), "w") as f:  # used by evaluate_mllm.py
            json.dump(spec, f, indent=1)
        write_video(render_acc1(mask0, spec["kicks"]), os.path.join(out_dir, "video_acc1", f"{name}.mkv"), lossless=True)
        write_video(render_traj(mask0), os.path.join(out_dir, "video_traj", f"{name}.mkv"), lossless=True)
        write_video(render_control_vis(image, mask0, spec["objects"], spec["kicks"], NUM_FRAMES, FPS),
                    os.path.join(out_dir, "control_vis", f"{name}.mp4"), lossless=False)
        rows.append([f"input_image/{name}.png", PROMPT, f"video_acc1/{name}.mkv", "", f"video_traj/{name}.mkv"])
    with open(os.path.join(out_dir, "metadata_control_test.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "prompt", "control_video", "control_video2", "control_video3"])
        writer.writerows(rows)
    print(f"{len(rows)} cases -> {out_dir}")


if __name__ == "__main__":
    main()
