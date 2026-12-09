"""
Optional labeled-accuracy comparison.

If the user provides per-frame predictions and ground-truth labels in JSON,
we compute per-class recall for baseline vs monitor and surface the delta.

Format (JSON):
    {
      "img_name.jpg": {
        "pred": ["fire", "smoke"],
        "true": ["fire"]
      },
      ...
    }
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PerClass:
    name: str
    support: int = 0       # number of frames with this true label
    recall: float = 0.0


@dataclass
class AccuracyDelta:
    baseline: dict[str, PerClass] = field(default_factory=dict)
    monitor: dict[str, PerClass] = field(default_factory=dict)
    delta_recall: dict[str, float] = field(default_factory=dict)


def _per_class_recall(labels: dict) -> dict[str, PerClass]:
    """labels: {img: {pred: [...], true: [...]}} → {class: PerClass}."""
    support: dict[str, int] = {}
    tp: dict[str, int] = {}
    for _, rec in labels.items():
        true = set(rec.get("true", []))
        pred = set(rec.get("pred", []))
        for cls in true:
            support[cls] = support.get(cls, 0) + 1
            if cls in pred:
                tp[cls] = tp.get(cls, 0) + 1
    out: dict[str, PerClass] = {}
    for cls, s in support.items():
        out[cls] = PerClass(name=cls, support=s,
                            recall=(tp.get(cls, 0) / s) if s else 0.0)
    return out


def compare(baseline_labels_path: Path, monitor_labels_path: Path) -> AccuracyDelta:
    baseline = json.loads(Path(baseline_labels_path).read_text())
    monitor = json.loads(Path(monitor_labels_path).read_text())
    b = _per_class_recall(baseline)
    m = _per_class_recall(monitor)
    delta = {}
    for cls in sorted(set(b) | set(m)):
        delta[cls] = (m.get(cls, PerClass(cls)).recall
                      - b.get(cls, PerClass(cls)).recall)
    return AccuracyDelta(baseline=b, monitor=m, delta_recall=delta)
