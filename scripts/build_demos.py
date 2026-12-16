"""Re-caption the two archived 20 Hz side-by-side replays using the original traces."""

import csv
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import cv2
from matplotlib import get_data_path
from PIL import Image, ImageColor, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "assets" / "demos"
CLIPS = {
    "low": (0.6, "16fa3845ebd59c8ea4c47fcaabf15f98ce961b56bbe1b03d4b7165125de62ec9"),
    "high": (1.4, "8f38b9f6c1dc86455d192b18a848ab36e58c1c3f58ad2788ef5f2a742b573baf"),
}
ENDINGS = {"success": "Success", "drop": "Drop", "timeout": "Timeout"}
NAVY, GRAY, ORANGE = "#14293D", "#526578", "#A64D13"
TEAL, RUST = "#00746D", "#A53826"
FPS, WIDTH, GAP = 20, 440, 16


@lru_cache
def font(size, bold=False):
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / filename), size)


def traces(friction):
    with (ROOT / "evaluation" / "data" / "heldout.csv").open(newline="") as stream:
        hashes = {r["request_id"]: r["record_sha256"] for r in csv.DictReader(stream)}
    pair = []
    for policy in ("scripted", "failure_aware_curriculum_seed47"):
        name = f"{policy}__reserved_combined_{friction}__1000"
        raw = (DEMOS / "traces" / f"{name}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes[name]:
            raise ValueError(f"Trace hash mismatch for {name}")
        row = json.loads(raw)
        if row["request_id"] != name or len(row["trace"]) != row["length"]:
            raise ValueError(f"Invalid trace for {name}")
        pair.append(row)
    if pair[0]["physical_start_sha256"] != pair[1]["physical_start_sha256"]:
        raise ValueError("The two policies must share an initial state")
    return pair


def draw_panel(image, draw, original, column, row, frame):
    # The first frame shows the settled grasp. Each subsequent frame is a
    # control endpoint. The source holds the shorter trial at its last frame.
    step = min(frame, row["length"])
    info = row["trace"][step - 1]["info"] if step else {}
    error = math.degrees(info["angle_goal"]) if step else 60.0
    hold = info.get("hold_count", 0)
    x = column * (WIDTH + GAP)
    label, accent = [("Scripted", GRAY), ("Failure-aware PPO", ORANGE)][column]
    draw.rectangle((x, 64, x + 5, 88), fill=accent)
    draw.text((x + 15, 76), label, font=font(21, True), fill=NAVY, anchor="lm")

    elapsed = f"{step / FPS:.2f} s"
    color = GRAY
    if step == row["length"]:
        elapsed = f"{ENDINGS[row['termination_reason']]} at {elapsed}"
        color = TEAL if row["success"] else RUST
    draw.text((x + WIDTH - 4, 76), elapsed, font=font(18, True), fill=color, anchor="rm")

    # Both 640 x 480 camera views have the same 112 px diagnostic header.
    left = column * 640 + 162
    image.paste(original.crop((left, 112, left + WIDTH, 476)), (x, 101))
    draw.text((x + 4, 493), "Error", font=font(19), fill=GRAY, anchor="lm")
    draw.text((x + 158, 493), f"{error:.2f}°", font=font(22, True), fill=NAVY, anchor="rm")
    draw.text((x + 191, 493), "Hold", font=font(19), fill=GRAY, anchor="lm")
    draw.text((x + 312, 493), f"{hold}/10", font=font(19, True), fill=NAVY, anchor="rm")
    for i in range(10):
        bar = x + 328 + 11 * i
        draw.rectangle((bar, 483, bar + 7, 502), fill=TEAL if i < hold else "#D8E2EA")


def render(name, friction, pair, original, frame):
    image = Image.new("RGB", (WIDTH * 2 + GAP, 522), "white")
    draw = ImageDraw.Draw(image)
    draw.text((2, 25), f"{name.title()} friction  ·  μ = {friction}", font=font(28, True),
              fill=NAVY, anchor="lm")
    draw.text((image.width - 4, 26), "Held-out replay  ·  PPO seed 47", font=font(20),
              fill=GRAY, anchor="rm")
    draw.line((0, 51, image.width, 51), fill="#D8E2EA", width=2)
    for column, row in enumerate(pair):
        draw_panel(image, draw, original, column, row, frame)
    return image


def build(name, friction, digest):
    source = DEMOS / f"{name}.mp4"
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected source video for {name}")
    pair = traces(friction)
    count = max(r["length"] for r in pair) + 1
    video = cv2.VideoCapture(str(source))
    frames = []
    try:
        if video.get(cv2.CAP_PROP_FPS) != FPS:
            raise ValueError(f"Cannot decode {source} at {FPS} Hz")
        for i in range(count):
            ok, pixels = video.read()
            if not ok or pixels.shape != (592, 1280, 3):
                raise ValueError(f"Missing or invalid frame {i}")
            original = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
            frames.append(render(name, friction, pair, original, i))
        if video.read()[0]:
            raise ValueError("More video frames than recorded steps")
    finally:
        video.release()

    # A common palette prevents color shifts. Leave the final result onscreen
    # for another 1.5 seconds before looping, with the terminal times visible.
    samples = Image.new("RGB", (frames[0].width, frames[0].height * 5))
    for j in range(5):
        samples.paste(frames[j * (count - 1) // 4], (0, frames[0].height * j))
    anchors = (NAVY, GRAY, ORANGE, TEAL, RUST, "white", "#D8E2EA", "#AB0000")
    palette = samples.quantize(colors=255 - len(anchors))
    colors = palette.getpalette()[:3 * (255 - len(anchors))]
    palette.putpalette(colors + [c for a in anchors for c in ImageColor.getrgb(a)])
    indexed = [img.quantize(palette=palette, dither=Image.Dither.NONE) for img in frames]
    durations = [1000 // FPS] * count
    durations[-1] += 1500
    target = source.with_suffix(".gif")
    indexed[0].save(target, save_all=True, append_images=indexed[1:], duration=durations,
                    loop=0, optimize=True, disposal=1)
    print(f"{target.name}   {count} frames   {target.stat().st_size:,} bytes")


if __name__ == "__main__":
    for name, (friction, digest) in CLIPS.items():
        build(name, friction, digest)
