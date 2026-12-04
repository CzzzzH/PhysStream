"""Create an in-the-wild test case <out_dir>/{input.png, mask.png, kicks.json}:

  1. input image   an LLM writes a scene prompt from a random theme, the camera of our training data and the rules of a
                   complexity level (prompts/), and GPT-image (IMAGE_MODEL) generates the image
  2. object masks  SAM 3 segments every listed object by its name
  3. camera        the image model does not always follow the camera of the prompt, so Depth Anything 3 estimates it:
                   a plane fitted to the support surface gives the camera tilt
  4. kicks         the LLM schedules (frame, object, kick type); the velocity changes are sampled on the support
                   surface (kick A: horizontal, kick B: also upward), rotated into the estimated camera frame and
                   scaled so that their largest component is 0.9 * 2.6 m/s
The LLM steps call Claude through the Anthropic API and step 1 GPT-image through the OpenAI API; fill in the keys
below (any other multimodal LLM can replace Claude by changing call_llm). SAM 3 and Depth Anything 3 need a GPU.
Then run dataset_toolkits/in_the_wild/make_conditions.py on the folder holding the cases (control_vis/ shows the kicks).

python dataset_toolkits/in_the_wild/build_case.py <complexity level 1-4> <seed> <out_dir>
"""
import base64
import io
import json
import os
import re
import sys

import cv2
import numpy as np
from PIL import Image

API_KEY_OPENAI = ""     # image model (step 1)
API_KEY_ANTHROPIC = ""  # LLM (steps 1 and 4)
IMAGE_MODEL = "gpt-image-2.5-sunburst"
DA3_MODEL = "models/DA3NESTED-GIANT-LARGE"
IMG_W, IMG_H = 832, 480
KICK_FRAMES = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44]
VELOCITY_RANGE = 2.6
V_SCALE = 0.9
PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
# Appended to the LLM's scene prompt before image generation.
SCENE_SUFFIX = (
    " All objects are rigid bodies resting stably upright on the surface. Wide shot from standing height looking down "
    "at the surface at about 30 degrees, wide-angle 24 mm lens (60-degree field of view), deep focus; the whole surface "
    "with its edges is visible and the objects take up only the middle part of the image — not a close-up or product "
    "shot. All object surfaces and the table surface should have simple, uniform or near-uniform matte textures — no "
    "busy patterns, no dense text, no intricate engravings. Photorealistic, clean, crisp details, natural colour "
    "grading, smooth colour "
    "gradients. No people, no animals, no liquids, no soft bodies. AVOID: grainy noise, high-frequency artifacts, "
    "dithering, speckled patches, muddy textures, blotchy colours, digital noise, moiré patterns, over-sharpening "
    "halos, JPEG compression artifacts."
)


def read_prompt(name):
    with open(os.path.join(PROMPT_DIR, name)) as f:
        return f.read()


def call_llm(prompt, image=None):
    """Text prompt (+ an optional PIL image) -> the LLM's reply."""
    import anthropic
    content = [{"type": "text", "text": prompt}]
    if image is not None:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        content.insert(0, {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                       "data": base64.b64encode(buf.getvalue()).decode()}})
    message = anthropic.Anthropic(api_key=API_KEY_ANTHROPIC).messages.create(
        model="claude-opus-4-7", max_tokens=4096, messages=[{"role": "user", "content": content}])
    return message.content[0].text


def parse_json(text):
    text = text[text.find("{"):text.rfind("}") + 1]
    return json.loads(re.sub(r",\s*([\]\}])", r"\1", text))


def write_scene_prompt(level, rng):
    """Step 1a -> (scene prompt, object names)."""
    themes = [line.strip() for line in read_prompt("themes.txt").splitlines() if line.strip()]
    theme = themes[int(rng.integers(len(themes)))]
    prompt = (
        "You are given a theme. Write a scene prompt (2-4 sentences) for an image-generation model, AND list the "
        "objects.\n\n"
        f"MANDATORY THEME: {theme}\n"
        "The surface type, objects, and background must all fit this theme.\n\n"
        f"=== SHARED RULES ===\n{read_prompt('scene_shared.txt')}\n\n"
        f"=== COMPLEXITY LEVEL ===\n{read_prompt(f'complexity_{level}_scene.txt')}\n\n"
        "Return EXACTLY one JSON object, no markdown, no other text:\n"
        '{"prompt": "<2-4 sentence scene prompt for the image model>",\n'
        ' "objects": ["<colour> <material> <object>", ...]}\n\n'
        "The \"objects\" list must contain every movable object resting on the surface that the prompt mentions "
        "(NOT the surface itself, other furniture or background items), using the exact same name. "
        "Each name must be a short [colour] [material] [object type] phrase.\n"
    )
    reply = parse_json(call_llm(prompt))
    return reply["prompt"] + SCENE_SUFFIX, reply["objects"]


def generate_image(prompt):
    """Step 1b: the image model generates the image, center-cropped to the 832:480 aspect ratio and resized."""
    from openai import OpenAI
    response = OpenAI(api_key=API_KEY_OPENAI).images.generate(model=IMAGE_MODEL, prompt=prompt, n=1, size="1536x1024")
    image = Image.open(io.BytesIO(base64.b64decode(response.data[0].b64_json))).convert("RGB")
    w, h = image.size
    crop_h = round(w * IMG_H / IMG_W)
    return image.crop((0, (h - crop_h) // 2, w, (h - crop_h) // 2 + crop_h)).resize((IMG_W, IMG_H), Image.LANCZOS)


def segment(image, names):
    """Step 2: SAM 3 text-prompt masks -> (instance mask with ids 1..N, objects): the most confident detection of each
    name; disconnected parts of a mask become separate objects; if a name finds nothing it is retried with its last
    two words, then its last word."""
    import torch
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    processor = Sam3Processor(build_sam3_image_model(), confidence_threshold=0.5)
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    object_names = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for name in names:
            for query in (name, " ".join(name.split()[-2:]), name.split()[-1]):
                state = processor.set_text_prompt(prompt=query, state=processor.set_image(image))
                candidates = [np.asarray(m.cpu().numpy() if hasattr(m, "cpu") else m).astype(bool).reshape(IMG_H, IMG_W)
                              for m in state.get("masks", [])]
                scores = [float(score) for score in state.get("scores", [])]
                if candidates:
                    break
            if not candidates:
                print(f"SAM 3 found no '{name}', skipped")
                continue
            n_cc, labels = cv2.connectedComponents(candidates[int(np.argmax(scores))].astype(np.uint8))
            blobs = [labels == cc for cc in range(1, n_cc)] if n_cc > 2 else [labels == 1]
            for cc, blob in enumerate(blobs, 1):
                if n_cc > 2 and blob.sum() <= 200:
                    continue
                mask[blob] = len(object_names) + 1
                object_names.append(f"{name} #{cc}" if n_cc > 2 else name)
    objects, relabeled = [], np.zeros_like(mask)
    for oid, name in enumerate(object_names, 1):
        ys, xs = np.nonzero(mask == oid)
        if len(xs) == 0:  # fully covered by a later object
            continue
        relabeled[mask == oid] = len(objects) + 1
        objects.append({"id": len(objects) + 1, "name": name, "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
    return relabeled, objects


def estimate_camera(image, mask):
    """Step 3: Depth Anything 3 -> rotation from the support-surface frame (x: along the surface to the image right,
    y: along the surface away from the camera, z: up) to the camera frame of the velocity maps (x right, y up, z toward
    the viewer), the camera tilt below horizontal and the horizontal field of view (deg). The support plane is the
    RANSAC plane of the back-projected pixels below the highest object base (without the objects), among the planes
    whose camera-facing normal points up in the image: the walls behind the objects are left out, walls facing the
    camera point down, floor and table are parallel."""
    from depth_anything_3.api import DepthAnything3
    pred = DepthAnything3.from_pretrained(DA3_MODEL).to(device="cuda").inference([np.array(image)])
    depth, K = pred.depth[0], pred.intrinsics[0]
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    objects = np.array(Image.fromarray(mask).resize((w, h), Image.NEAREST))
    top = min(np.nonzero(objects == oid)[0].max() for oid in np.unique(objects[objects > 0])) - h // 12
    keep = (v >= top) & (objects == 0) & (depth > 0)
    points = np.stack([(u - K[0, 2]) * depth / K[0, 0], (v - K[1, 2]) * depth / K[1, 1], depth], axis=-1)[keep]
    rng = np.random.default_rng(0)
    sample = points[rng.choice(len(points), min(len(points), 20000), replace=False)]
    tolerance = 0.01 * np.median(points[:, 2])
    best_count, best = 0, None
    for _ in range(1000):
        p = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(normal) < 1e-12:
            continue
        normal /= np.linalg.norm(normal) * (1 if normal[2] < 0 else -1)  # facing the camera
        if normal[1] > -0.3:  # walls facing the camera point down in the image, the support surface points up
            continue
        count = int((np.abs((sample - p[0]) @ normal) < tolerance).sum())
        if count > best_count:
            best_count, best = count, (p[0], normal)
    assert best is not None, "no upward-facing support surface found below the objects"
    inliers = points[np.abs((points - best[0]) @ best[1]) < tolerance]
    normal = np.linalg.svd(inliers - inliers.mean(axis=0), full_matrices=False)[2][2]
    up = np.array([normal[0], -normal[1], -normal[2]])  # OpenCV (y down, z forward) -> (y up, z toward the viewer)
    up = up if up[1] > 0 else -up
    right = np.array([1.0, 0.0, 0.0]) - up[0] * up
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(up, right), up], axis=1)
    tilt = float(np.degrees(np.arcsin(np.clip(up[2], -1, 1))))
    fov = float(np.degrees(2 * np.arctan(w / (2 * K[0, 0]))))
    return rotation, tilt, fov


def schedule_kicks(image, objects, level):
    """Step 4a: the LLM picks [{frame, object_id, type}] (no velocities)."""
    object_lines = "\n".join(f"  id={o['id']} name='{o['name']}' bbox={o['bbox']}" for o in objects)
    prompt = (
        "You are scheduling kicks for a 49-frame, 16-fps physics clip. Objects are already pixel-segmented; their "
        "ids/names/bboxes are given below. Your job: pick which objects to kick at which kick frames and what kick "
        "type, following the level-specific policy.\n\n"
        f"Allowed kick frames: {KICK_FRAMES}.\n"
        "Per object: max 3 kicks total, min 8-frame gap.\n"
        "Per frame: max 2 objects kicked.\n"
        "Frame 0 must always have at least one kick.\n\n"
        "Return EXACTLY one JSON object, no markdown:\n"
        '{"kicks":[{"frame":<int>,"object_id":<int>,"type":"A"|"B"}, ...]}\n'
        "Do NOT include velocity values; the velocities are sampled downstream.\n\n"
        f"=== GENERAL GUIDANCE ===\n{read_prompt('general_guidance.txt')}\n"
        f"=== COMPLEXITY LEVEL {level} CONDITION ===\n{read_prompt(f'complexity_{level}_condition.txt')}\n"
        f"=== OBJECTS ===\n{object_lines}\n\n"
        "=== IMAGE === (attached)\n"
    )
    return parse_json(call_llm(prompt, image))["kicks"]


def sample_velocity(kick_type, rng, rotation):
    """Step 4b: velocity change on the support surface (kick A horizontal, kick B also upward), rotated into the camera
    frame and scaled so that its largest component is V_SCALE * VELOCITY_RANGE -> (v_table, v_cam)."""
    sx, sy = rng.choice([-1, 1]), rng.choice([-1, 1])
    if kick_type == "A":
        v = [sx * rng.uniform(0.5, 1.0), sy * rng.uniform(0.5, 1.0), 0.0]
    else:
        v = [sx * rng.uniform(1.0, 1.5), sy * rng.uniform(1.0, 1.5), rng.uniform(1.0, 1.5)]
    v_cam = rotation @ np.array(v, dtype=np.float64)
    v_cam *= V_SCALE * VELOCITY_RANGE / np.abs(v_cam).max()
    return [round(float(c), 4) for c in v], [round(float(c), 4) for c in v_cam]


def main():
    level, seed, out_dir = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    rng = np.random.default_rng(seed)
    scene_prompt, names = write_scene_prompt(level, rng)
    image = generate_image(scene_prompt)
    mask, objects = segment(image, names)
    rotation, tilt, fov = estimate_camera(image, mask)
    print(f"camera: tilt {tilt:.0f} deg, horizontal FOV {fov:.0f} deg (training data: 15-45, 60)")
    kicks = []
    for k in schedule_kicks(image, objects, level):
        v_table, v_cam = sample_velocity(str(k["type"]), rng, rotation)
        kicks.append({"frame": int(k["frame"]), "object_id": int(k["object_id"]), "type": str(k["type"]),
                      "v_table": v_table, "v_cam": v_cam, "v_scale": V_SCALE})
    os.makedirs(out_dir, exist_ok=True)
    image.save(os.path.join(out_dir, "input.png"))
    Image.fromarray(mask).save(os.path.join(out_dir, "mask.png"))
    with open(os.path.join(out_dir, "kicks.json"), "w") as f:
        json.dump({"scene_prompt": scene_prompt, "camera": {"tilt_deg": round(tilt, 1), "hfov_deg": round(fov, 1)},
                   "objects": objects, "kicks": kicks}, f, indent=1)


if __name__ == "__main__":
    main()
