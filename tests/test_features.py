from pathlib import Path

import numpy as np

from cvdrift.features import compute_features, list_images


EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_list_images():
    paths = list_images(EXAMPLES / "baseline")
    assert len(paths) == 12
    assert all(p.suffix == ".jpg" for p in paths)


def test_compute_features_shape_and_types():
    paths = list_images(EXAMPLES / "baseline")
    f = compute_features(paths[0])
    assert 0 <= f.brightness <= 255
    assert f.sharpness >= 0
    assert isinstance(f.hsv_hist, np.ndarray)
    assert f.hsv_hist.shape == (16 * 16,)
    assert f.height > 0 and f.width > 0


def test_brightness_differs_between_baseline_and_monitor():
    b_paths = list_images(EXAMPLES / "baseline")
    m_paths = list_images(EXAMPLES / "monitor")
    b_bright = np.mean([compute_features(p).brightness for p in b_paths])
    m_bright = np.mean([compute_features(p).brightness for p in m_paths])
    # monitor was generated at 60% brightness
    assert m_bright < b_bright * 0.85
