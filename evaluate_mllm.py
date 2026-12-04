"""In-the-wild evaluation (VideoPhy-style): GPT-4o rates Semantic Adherence (SA) and Physical Commonsense (PC) on a
1-5 Likert scale from the input image, the kick specification and 8 evenly spaced frames of the generated video.

python evaluate_mllm.py --gen_dir <output dir> --data_dir <in-the-wild data dir from dataset_toolkits/in_the_wild/make_conditions.py>
"""
import argparse
import base64
import io
import json
import os
import re

import cv2
import numpy as np
from PIL import Image

from eval_utils.data import generated_videos, read_rows

API_KEY = ""  # your OpenAI API key
MODEL, TEMPERATURE, NUM_FRAMES = "gpt-4o", 0.3, 8
SYSTEM_PROMPT = """\
You are evaluating a physics-grounded image-to-video generation model.

You will receive:
1. An input image showing a static indoor scene with rigid-body objects on a surface.
2. A kick specification (JSON) describing instantaneous velocity impulses applied to \
objects at specific frames — this is the intended physical interaction.
3. A sequence of evenly-spaced frames from the generated video.

=== KICK SPECIFICATION ===
Each kick has:
- "frame": the frame index (0–48) when the impulse is applied.
- "object_id": which object receives the kick.
- "type": "A" (horizontal plane only) or "B" (includes an upward component against gravity).
- "v_table": [vx, vy, vz] velocity in TABLE-SURFACE coordinates. \
  For type "A", v_table vz = 0 (stays on surface). For type "B", v_table vz > 0 means \
  the object lifts off the surface (launched upward against gravity).
- "v_cam": [vx, vy, vz] velocity in CAMERA coordinates:
    vx > 0 → object moves RIGHT in the image
    vx < 0 → object moves LEFT
    vy > 0 → object moves UP in the image
    vy < 0 → object moves DOWN
    vz > 0 → object moves TOWARD camera (appears bigger)
    vz < 0 → object moves AWAY from camera (appears smaller)
- "v_scale": scales the velocity magnitude (0.5–1.0). Higher = faster motion.

Note: whether an object lifts off the surface is determined by v_table's vz (not v_cam's vz). \
A positive v_table vz means the object is launched upward from the surface plane.

=== EVALUATION CRITERIA ===
Rate the generated video on two criteria using a 5-point Likert scale (1 = poor, 5 = excellent):

1. **Semantic Adherence (SA)**: How well does the generated video match the intended \
scene description? The video should start from the input image, objects should be \
recognizable, and the overall scene should be preserved.

2. **Physical Commonsense (PC)**: Does the object motion follow physically plausible \
dynamics given the applied kicks? Consider: correct direction of motion, realistic \
sliding/tumbling/bouncing, proper deceleration due to friction, plausible collisions, \
and gravity effects for type-B (upward) kicks.

=== OUTPUT FORMAT ===
Return EXACTLY one line, no other text:
SA=X, PC=Y
where X and Y are integers from 1 to 5."""


def to_jpeg_b64(image):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def video_frames_b64(path):
    cap = cv2.VideoCapture(path)
    frames = []
    for idx in np.linspace(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1, NUM_FRAMES, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(to_jpeg_b64(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
    cap.release()
    return frames


def rate(client, image_path, video_path, kick_spec, prompt_text):
    content = [
        {"type": "text", "text": f"Scene description: {prompt_text}\n\n=== KICK SPEC ===\n{json.dumps(kick_spec, indent=2)}"},
        {"type": "text", "text": "Input image (frame 0):"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                                                   + to_jpeg_b64(Image.open(image_path).convert("RGB").resize((832, 480)))}},
    ]
    frames = video_frames_b64(video_path)
    content.append({"type": "text", "text": f"Generated video ({len(frames)} evenly-spaced frames):"})
    content += [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{f}"}} for f in frames]
    reply = client.chat.completions.create(
        model=MODEL, temperature=TEMPERATURE, max_tokens=512,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}],
    ).choices[0].message.content.strip()
    sa, pc = (re.search(rf"{key}\s*=\s*(\d)", reply) for key in ("SA", "PC"))
    return int(sa.group(1)), int(pc.group(1))


def main():
    from openai import OpenAI
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen_dir", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--csv", default="metadata_control_test.csv")
    args = parser.parse_args()
    client = OpenAI(api_key=API_KEY)
    rows = read_rows(args.data_dir, args.csv)
    scores = {}
    for idx, gen_path in generated_videos(args.gen_dir).items():
        name = os.path.splitext(os.path.basename(rows[idx]["video"]))[0]
        with open(os.path.join(args.data_dir, "kick_spec", f"{name}.json")) as f:
            kick_spec = json.load(f)
        scores[name] = rate(client, os.path.join(args.data_dir, rows[idx]["video"]), gen_path, kick_spec, rows[idx]["prompt"])
        print(name, "SA=%d PC=%d" % scores[name])
    results = {"sa": float(np.mean([s[0] for s in scores.values()])), "pc": float(np.mean([s[1] for s in scores.values()])),
               "per_video": scores}
    print(f"SA={results['sa']:.2f} PC={results['pc']:.2f}")
    with open(os.path.join(args.gen_dir, "mllm_results.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
