"""Positional maps of the scene memory: camera-space positions (OpenCV axes: x right, y down, z forward) normalized
with the per-axis center and the common half range of the first frame, which are kept for the whole video. The same
normalization is used for the maps rendered with the SAGE data (dataset_toolkits/sage/generate_scenes.py), the Depth
Anything 3 labels (dataset_toolkits/estimate_position_da3.py) and the online estimate at inference
(pipelines/causal/memory.py)."""
import numpy as np


def normalization(positions):
    """Positions [..., 3] of the first frame -> per-axis center (min + max) / 2 and common half range (max - min) / 2,
    whose max / min are taken over all three coordinates together."""
    axes = tuple(range(positions.ndim - 1))
    return (positions.min(axis=axes) + positions.max(axis=axes)) / 2, (positions.max() - positions.min()) / 2


def to_positional_map(positions, center, half_range):
    """Positions [..., 3] -> uint8 positional map: (p - center) / half_range, clipped to [-1, 1] and mapped to [0, 255]."""
    return (((positions - center) / (half_range + 1e-8) + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
