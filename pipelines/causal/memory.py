"""Online memory of the autoregressive inference: the frames generated so far are turned into the positional map
(Depth Anything 3) and the tracking map (SAM 2) that condition the next latent frame, encoded like the maps of the
training data (rendered with the SAGE clips, or labeled with dataset_toolkits/estimate_position_da3.py)."""
import contextlib
import os
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image

from pipelines.utils.position import normalization, to_positional_map
from pipelines.utils.tracking import TRAJ_PALETTE


@contextlib.contextmanager
def silence():
    """Mute the progress bars / logs that DA3 and SAM2 print for every chunk."""
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
        yield


def to_uint8(frame):
    """[C, H, W] tensor in [0, 1] -> [H, W, C] uint8 array."""
    return (frame.float().permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)


class DA3PositionEstimator:
    """Camera-space positional map from Depth Anything 3: back-project the predicted depth with the predicted
    intrinsics (OpenCV camera frame), normalize with the center / half range of the first chunk of the video (frame 0,
    kept fixed for the rest of the video, pipelines/utils/position.py) and quantize to uint8 like the training videos."""

    def __init__(self, model_path, device="cuda", process_res=720):
        from depth_anything_3.api import DepthAnything3
        self.model = DepthAnything3.from_pretrained(model_path).to(device=device)
        self.process_res = process_res
        self.reset()

    def reset(self):
        self.center, self.half_range = None, None

    @torch.no_grad()
    def estimate(self, frames):
        """frames: list of [H, W, 3] uint8 RGB -> list of [H, W, 3] uint8 positional-map frames."""
        H, W = frames[0].shape[:2]
        with silence():
            pred = self.model.inference(frames, process_res=self.process_res)
        depth, intrinsics = pred.depth, pred.intrinsics  # [T, Hd, Wd], [T, 3, 3]
        uu, vv = np.meshgrid(np.arange(depth.shape[2]), np.arange(depth.shape[1]))
        positions = np.stack([np.stack([(uu - K[0, 2]) * d / K[0, 0], (vv - K[1, 2]) * d / K[1, 1], d], axis=-1)
                              for d, K in zip(depth, intrinsics)])  # [T, Hd, Wd, 3]
        if self.center is None:
            self.center, self.half_range = normalization(positions)
        vis = to_positional_map(positions, self.center, self.half_range)
        out = []
        for t in range(len(frames)):
            img = Image.fromarray(vis[t])
            if img.size != (W, H):
                img = img.resize((W, H), Image.BILINEAR)
            out.append(np.array(img))
        return out

    def __call__(self, frames):
        """frames: [T, 3, H, W] in [0, 1] -> positional map [3, T, H, W] in [-1, 1]."""
        out = np.stack(self.estimate([to_uint8(frame) for frame in frames])).astype(np.float32) / 255.0 * 2.0 - 1.0
        return torch.from_numpy(out).permute(3, 0, 1, 2).to(device=frames.device, dtype=frames.dtype)


class SAM2TrackingEstimator:
    """Tracking map from SAM 2: the objects (palette colors) in the first frame of the tracking video are tracked
    through the generated frames, and every tracked region is painted with its object color. One SAM 2 state is
    kept across chunks, so each call only processes the newly generated frames."""

    # config: a config name of the sam2 package (not a file of this repository)
    def __init__(self, checkpoint, config="configs/sam2.1/sam2.1_hiera_l.yaml", device="cuda"):
        from sam2.build_sam import build_sam2_video_predictor
        self.predictor = build_sam2_video_predictor(config, checkpoint, device=device)
        self.device = torch.device(device)
        self.image_size = self.predictor.image_size
        self.img_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[:, None, None]
        self.img_std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[:, None, None]
        self.reset()

    def reset(self):
        self.state, self.obj_colors, self.num_processed = None, None, 0

    @staticmethod
    def extract_objects(traj_first_frame, tol=5, min_pixels=50):
        """[H, W, 3] uint8 first frame of a tracking video -> {object index: (binary mask, color)}."""
        objects = {}
        for color in TRAJ_PALETTE:
            mask = np.abs(traj_first_frame.astype(np.int16) - np.array(color, dtype=np.int16)).max(axis=-1) < tol
            if int(mask.sum()) >= min_pixels:
                objects[len(objects)] = (mask, np.array(color, dtype=np.uint8))
        return objects

    def preprocess(self, frames):
        """[T, 3, H, W] in [0, 1] -> SAM 2 input [T, 3, S, S] (PIL bilinear resize + ImageNet normalization)."""
        out = torch.empty(frames.shape[0], 3, self.image_size, self.image_size, device=self.device)
        for t, frame in enumerate(frames):
            image = Image.fromarray(to_uint8(frame)).convert("RGB").resize((self.image_size, self.image_size))
            out[t] = torch.from_numpy(np.array(image).astype(np.float32) / 255.0).permute(2, 0, 1).to(self.device)
        return (out - self.img_mean) / self.img_std

    def init_state(self, images, height, width):
        state = {
            "images": images, "num_frames": images.shape[0], "offload_video_to_cpu": False,
            "offload_state_to_cpu": False, "video_height": height, "video_width": width,
            "device": self.device, "storage_device": self.device, "point_inputs_per_obj": {},
            "mask_inputs_per_obj": {}, "cached_features": {}, "constants": {}, "obj_id_to_idx": OrderedDict(),
            "obj_idx_to_id": OrderedDict(), "obj_ids": [], "output_dict_per_obj": {},
            "temp_output_dict_per_obj": {}, "frames_tracked_per_obj": {},
        }
        self.predictor._get_image_feature(state, frame_idx=0, batch_size=1)
        return state

    @torch.no_grad()
    def __call__(self, frames, traj_first_frame):
        """frames: newly generated [T, 3, H, W] in [0, 1]; traj_first_frame: [3, H, W] in [-1, 1]
        -> tracking map of the new frames [3, T, H, W] in [-1, 1]."""
        T, _, H, W = frames.shape
        images = self.preprocess(frames)
        with silence(), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if self.state is None:
                objects = self.extract_objects(to_uint8((traj_first_frame.float() + 1) / 2))
                self.obj_colors = {k: color for k, (_, color) in objects.items()}
                if objects:
                    self.state = self.init_state(images, H, W)
                    for k, (mask, _) in objects.items():
                        self.predictor.add_new_mask(inference_state=self.state, frame_idx=0, obj_id=k + 1,
                                                    mask=mask.astype(np.float32))
            else:
                self.state["images"] = torch.cat([self.state["images"], images], dim=0)
                self.state["num_frames"] = self.state["images"].shape[0]

            traj_maps = np.zeros((T, H, W, 3), dtype=np.uint8)
            if self.obj_colors:
                best_logit = np.full((T, H, W), -np.inf, dtype=np.float32)
                for frame_idx, obj_ids, logits in self.predictor.propagate_in_video(
                        self.state, start_frame_idx=self.num_processed, max_frame_num_to_track=T):
                    t = frame_idx - self.num_processed
                    if not 0 <= t < T:
                        continue
                    for j, obj_id in enumerate(obj_ids):
                        logit = logits[j, 0].float().cpu().numpy()
                        if logit.shape != (H, W):
                            logit = np.array(Image.fromarray(logit).resize((W, H), Image.BILINEAR))
                        update = (logit > 0.0) & (logit > best_logit[t])  # overlapping objects: keep the most confident
                        traj_maps[t][update] = self.obj_colors[obj_id - 1]
                        best_logit[t][update] = logit[update]
        self.num_processed += T
        traj = torch.from_numpy(traj_maps.astype(np.float32) / 255.0 * 2.0 - 1.0).permute(3, 0, 1, 2)
        return traj.to(device=frames.device, dtype=frames.dtype)
