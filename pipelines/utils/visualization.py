"""Visualization of the kicks of an in-the-wild case (control_vis/ of dataset_toolkits/in_the_wild/make_conditions.py)."""
import numpy as np
from PIL import Image, ImageDraw

from .tracking import TRAJ_PALETTE

ARROW_LENGTH, ARROW_WIDTH, ARROW_HEAD_LEN, ARROW_HEAD_HALF_W = 96, 16, 44, 28
ARROW_COLOR = (224, 32, 32)
MASK_OVERLAY_ALPHA = 0.4


def render_control_vis(image, mask0, objects, kicks, num_frames=49, fps=16):
    """For one second after each kick: the kicked objects highlighted and an arrow along (vx, vy) in the image
    (solid: horizontal kick A, dashed: kick B with a vertical component)."""
    boxes = {int(o["id"]): o["bbox"] for o in objects}
    frames = []
    for j in range(num_frames):
        frame = np.array(image)
        active = [k for k in kicks if int(k["frame"]) <= j < int(k["frame"]) + fps]
        for oid in {int(k["object_id"]) for k in active}:
            region = mask0 == oid
            color = np.array(TRAJ_PALETTE[(oid - 1) % len(TRAJ_PALETTE)], dtype=np.float32)
            frame[region] = ((1 - MASK_OVERLAY_ALPHA) * frame[region] + MASK_OVERLAY_ALPHA * color).astype(np.uint8)
        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img)
        for k in active:
            x1, y1, x2, y2 = boxes[int(k["object_id"])]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            dx, dy = float(k["v_cam"][0]), -float(k["v_cam"][1])  # camera Y points up, image y down
            norm = (dx ** 2 + dy ** 2) ** 0.5
            if norm < 1e-6:
                continue
            ux, uy = dx / norm, dy / norm
            tip_x, tip_y = cx + ux * ARROW_LENGTH, cy + uy * ARROW_LENGTH
            draw.polygon([(tip_x + ux * ARROW_HEAD_LEN, tip_y + uy * ARROW_HEAD_LEN),
                          (tip_x - uy * ARROW_HEAD_HALF_W, tip_y + ux * ARROW_HEAD_HALF_W),
                          (tip_x + uy * ARROW_HEAD_HALF_W, tip_y - ux * ARROW_HEAD_HALF_W)], fill=ARROW_COLOR)
            segments = [(d / 6, (d + 0.5) / 6) for d in range(6)] if k["type"] == "B" else [(0, 1)]
            for t0, t1 in segments:
                draw.line([(cx + (tip_x - cx) * t0, cy + (tip_y - cy) * t0),
                           (cx + (tip_x - cx) * t1, cy + (tip_y - cy) * t1)], fill=ARROW_COLOR, width=ARROW_WIDTH)
        frames.append(np.array(img))
    return frames
