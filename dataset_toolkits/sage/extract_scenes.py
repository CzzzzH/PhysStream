"""Unzip the SAGE-10k scenes: <scenes_dir>/<date>_<time>_layout_<scene_id>.zip -> <scenes_dir>/<scene_id>/

python dataset_toolkits/sage/extract_scenes.py <sage_dir>/scenes
"""
import glob
import os
import sys
import zipfile
from multiprocessing import Pool


def extract(zip_path):
    scene_id = os.path.basename(zip_path)[:-len(".zip")].rsplit("_", 1)[-1]
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(os.path.join(os.path.dirname(zip_path), scene_id))


if __name__ == "__main__":
    zips = sorted(glob.glob(os.path.join(sys.argv[1], "*.zip")))
    with Pool(16) as pool:
        pool.map(extract, zips)
    print(f"extracted {len(zips)} scenes")
