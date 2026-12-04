"""Evaluate generated SAGE test videos (outputs of inference_stage2.py or inference_stage1.py).

python evaluate.py --gen_dir <output_dir> --data_dir <SAGE data dir> --csv metadata_control_test.csv \
    --fvd_reference data/sage_test/fvd_reference_i3d.npy --sam2_checkpoint models/sam2.1_hiera_large.pt
Row i of the CSV is compared with <gen_dir>/generation/{i:05d}.mp4. Results: <gen_dir>/eval_results.json.
The ground-truth CoTracker tracks are cached in --gt_cache_dir (default <data_dir>/gt_tracks/<csv name>) and reused.
"""
import argparse
import json
import os

from eval_utils import consistency, fvd, fvmd, photometric, trajectory
from eval_utils.data import generated_videos, read_rows

METRICS = ("fvd", "fvmd", "trajectory", "consistency", "photometric")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen_dir", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--csv", default="metadata_control_test.csv")
    parser.add_argument("--fvd_reference", help="I3D features of the FVD reference videos (.npy) or a folder of reference videos (*.mkv)")
    parser.add_argument("--sam2_checkpoint", default="models/sam2.1_hiera_large.pt")
    parser.add_argument("--gt_cache_dir", help="cache of the ground-truth tracks (default: <data_dir>/gt_tracks/<csv name>)")
    parser.add_argument("--metrics", nargs="+", default=list(METRICS), choices=METRICS)
    args = parser.parse_args()

    rows = read_rows(args.data_dir, args.csv)
    gen = {i: p for i, p in generated_videos(args.gen_dir).items() if i < len(rows)}
    gt = {i: os.path.join(args.data_dir, rows[i]["video"]) for i in gen}
    traj = {i: os.path.join(args.data_dir, rows[i]["control_video3"]) for i in gen}
    print(f"{len(gen)} generated videos")

    results = {}
    if "fvd" in args.metrics:
        results.update(fvd.run(list(gen.values()), args.fvd_reference))
    if "fvmd" in args.metrics:
        results.update(fvmd.run(gen, gt, os.path.join(args.gen_dir, "fvmd_frames")))
    if "trajectory" in args.metrics:
        cache_dir = args.gt_cache_dir or os.path.join(args.data_dir, "gt_tracks", os.path.splitext(args.csv)[0])
        results.update(trajectory.run([(i, gen[i], gt[i], traj[i]) for i in gen], cache_dir))
    if "consistency" in args.metrics:
        results.update(consistency.run([(gen[i], traj[i]) for i in gen], args.sam2_checkpoint))
    if "photometric" in args.metrics:
        results.update(photometric.run(list(gen.values())))
    print(json.dumps(results, indent=1))
    with open(os.path.join(args.gen_dir, "eval_results.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
