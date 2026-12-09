"""
Generate synthetic baseline + monitor frames so the repo is runnable
without needing to bring your own dataset.

Baseline: well-lit scene with simulated objects.
Monitor:  slightly darker + blurred, simulating a dimmer, dirtier camera.

Run:  python examples/_generate.py
"""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "baseline"
MON = ROOT / "monitor"
BASE.mkdir(exist_ok=True)
MON.mkdir(exist_ok=True)


def scene(seed: int, brightness: float = 1.0, blur: int = 0):
    rng = np.random.default_rng(seed)
    img = np.full((360, 640, 3), 40, dtype=np.uint8)  # dark background

    # a few colored "objects"
    for _ in range(rng.integers(3, 7)):
        x1 = rng.integers(20, 500)
        y1 = rng.integers(20, 280)
        x2 = x1 + rng.integers(40, 120)
        y2 = y1 + rng.integers(40, 80)
        color = tuple(int(c) for c in rng.integers(60, 240, size=3))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)

    # a few circles
    for _ in range(rng.integers(2, 5)):
        cx = rng.integers(40, 600)
        cy = rng.integers(40, 320)
        r = rng.integers(10, 35)
        color = tuple(int(c) for c in rng.integers(60, 240, size=3))
        cv2.circle(img, (cx, cy), r, color, -1)

    if brightness != 1.0:
        img = np.clip(img.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
    if blur > 0:
        img = cv2.GaussianBlur(img, (blur * 2 + 1, blur * 2 + 1), 0)
    return img


for i in range(12):
    cv2.imwrite(str(BASE / f"frame_{i:03d}.jpg"), scene(seed=1000 + i))

# monitor: 60% brightness, blur=3  → should breach brightness + sharpness
for i in range(12):
    cv2.imwrite(str(MON / f"frame_{i:03d}.jpg"),
                scene(seed=1000 + i, brightness=0.6, blur=3))

print("baseline:", len(list(BASE.glob("*.jpg"))), "frames")
print("monitor: ", len(list(MON.glob("*.jpg"))), "frames")
