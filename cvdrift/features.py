"""
Per-frame low-level features: brightness, sharpness, HSV histograms.

Uses opencv-python-headless. Images are loaded as BGR, converted to HSV where
needed. All features are cheap (sub-ms per frame on a typical laptop).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class FrameFeatures:
    path: str
    brightness: float          # mean V channel (0-255)
    sharpness: float           # Laplacian variance
    hsv_hist: np.ndarray       # flat histogram (H x S), normalized
    height: int
    width: int


def _load_bgr(path: Path):
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"could not read {path}")
    return img


def compute_features(path: Path, *, hist_bins: tuple[int, int] = (16, 16)) -> FrameFeatures:
    import cv2
    img = _load_bgr(path)
    h, w = img.shape[:2]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    brightness = float(hsv[:, :, 2].mean())

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    hist = cv2.calcHist([hsv], [0, 1], None, list(hist_bins), [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    hist = hist.flatten()

    return FrameFeatures(
        path=str(path), brightness=brightness, sharpness=sharpness,
        hsv_hist=hist, height=h, width=w,
    )


def list_images(root: Path) -> list[Path]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    paths = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            paths.append(p)
    return paths


def features_for_folder(root: Path, *, max_frames: int | None = None) -> list[FrameFeatures]:
    paths = list_images(root)
    if max_frames:
        paths = paths[:max_frames]
    return [compute_features(p) for p in paths]
