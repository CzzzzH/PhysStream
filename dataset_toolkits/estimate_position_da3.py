"""Optional: label the positional maps of the training clips with Depth Anything 3 instead of using the rendered ones,
exactly like the online memory at inference (pipelines/causal/memory.py): the frames are processed in the
latent-chunk groups [0], [1-4], [5-8], ..., each group on its own, and the normalization of the first group (frame 0,
pipelines/utils/position.py, the same as for the rendered maps) is kept for the whole clip. Our released Stage-2 model was
trained with the rendered maps instead (normalized over all 49 frames of each clip, see README.md).

python dataset_toolkits/estimate_position_da3.py <data_dir> <DA3 model> [shard num_shards]
Reads the `video` column of metadata_control_train.csv and overwrites its `control_video2` videos (video_position/*.mkv).
"""
import csv
import os
import subprocess
import sys

import imageio
import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
from pipelines.causal.memory import DA3PositionEstimator

HEIGHT, WIDTH, FPS, NUM_FRAMES = 480, 832, 16, 49


def load_frames(path):
    reader = imageio.get_reader(path)
    frames = []
    for i in range(min(NUM_FRAMES, reader.count_frames())):
        image = Image.fromarray(np.array(reader.get_data(i))).convert("RGB")
        if image.size != (WIDTH, HEIGHT):
            image = image.resize((WIDTH, HEIGHT), Image.BILINEAR)
        frames.append(np.array(image))
    reader.close()
    return frames


def write_ffv1(frames, path):
    """Same encoding as the rendered videos: lossless FFV1, rgb24, 16 fps."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
                    "-framerate", str(FPS), "-i", "pipe:0", "-c:v", "ffv1", "-level", "3", "-pix_fmt", "rgb24", path],
                   input=np.stack(frames).tobytes(), check=True, capture_output=True)


def main():
    data_dir, model_path = sys.argv[1:3]
    shard, num_shards = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    with open(os.path.join(data_dir, "metadata_control_train.csv")) as f:
        rows = list(csv.DictReader(f))[shard::num_shards]
    da3 = DA3PositionEstimator(model_path)
    for row in tqdm(rows):
        frames = load_frames(os.path.join(data_dir, row["video"]))
        da3.reset()
        positions = da3.estimate(frames[:1])
        for start in range(1, len(frames), 4):  # one latent frame = 4 pixel frames
            positions += da3.estimate(frames[start:start + 4])
        out_path = os.path.join(data_dir, row["control_video2"])
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        write_ffv1(positions, out_path)


if __name__ == "__main__":
    main()
