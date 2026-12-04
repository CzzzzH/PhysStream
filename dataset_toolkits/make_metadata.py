"""Split the rendered clips of a SAGE dataset folder and write metadata_control_{train,test,test_full}.csv.

python dataset_toolkits/make_metadata.py <data_dir>

All clips with a video, a velocity video and a tracking video (or their cached latents) are shuffled with
random.seed(SEED). The first HOLDOUT_RATIO of the clips form the full held-out pool, and the rest form the training set.
The first NUM_TEST_CLIPS clips from that pool form the test set used for evaluation.
Columns: video (target), prompt, control_video (velocity increment), control_video2 (positional map, rendered or
labeled with estimate_position_da3.py), control_video3 (tracking map).
"""
import csv
import os
import random
import sys

SEED = 42
HOLDOUT_RATIO = 0.005
NUM_TEST_CLIPS = 64
# One prompt for all clips: the image and the conditions carry the scene content and the motion.
PROMPT = ("A photorealistic indoor room scene. Everyday rigid objects resting on tables, shelves and other furniture "
          "are pushed by unseen forces and move as undeformable solid bodies, sliding, tumbling, bouncing and colliding "
          "without bending, stretching or deforming, under soft realistic lighting and shadows.")


def rendered(data_dir, name):
    """A clip counts as rendered if its video, velocity and tracking videos (or their cached latents) exist."""
    return all(any(os.path.exists(os.path.join(data_dir, folder, name + ext)) for ext in (".mkv", ".pt"))
               for folder in ("video", "video_acc1", "video_traj"))


def main():
    data_dir = sys.argv[1]
    names = sorted({os.path.splitext(f)[0] for f in os.listdir(os.path.join(data_dir, "video"))})
    names = [n for n in names if rendered(data_dir, n)]
    random.seed(SEED)
    random.shuffle(names)
    num_held_out = max(1, round(len(names) * HOLDOUT_RATIO))
    held_out = names[:num_held_out]
    splits = {
        "train": names[num_held_out:],
        "test": held_out[:NUM_TEST_CLIPS],
        "test_full": held_out,
    }
    for split, clips in splits.items():
        with open(os.path.join(data_dir, f"metadata_control_{split}.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["video", "prompt", "control_video", "control_video2", "control_video3"])
            writer.writerows([f"video/{n}.mkv", PROMPT, f"video_acc1/{n}.mkv", f"video_position/{n}.mkv",
                              f"video_traj/{n}.mkv"] for n in sorted(clips))
        print(f"{split}: {len(clips)} clips")


if __name__ == "__main__":
    main()
