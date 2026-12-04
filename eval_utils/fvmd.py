"""FVMD (Frechet Video Motion Distance, https://github.com/DSL-Lab/FVMD-frechet-video-motion-distance) between
generated and ground-truth videos; frames are extracted as JPEGs first."""
import os
import subprocess


def extract_frames(video_path, out_dir, max_frames=49):
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-i", video_path, "-vframes", str(max_frames), "-q:v", "2",
                    os.path.join(out_dir, "%04d.jpg")], capture_output=True, check=True)


def run(gen_videos, gt_videos, work_dir):
    """gen_videos / gt_videos: {row index: path}."""
    from fvmd import fvmd
    for name, videos in (("gen", gen_videos), ("gt", gt_videos)):
        for idx, path in videos.items():
            extract_frames(path, os.path.join(work_dir, name, f"{idx:05d}"))
    score = fvmd(log_dir=os.path.join(work_dir, "logs"), gen_path=os.path.join(work_dir, "gen"),
                 gt_path=os.path.join(work_dir, "gt"))
    return {"fvmd": float(score)}
