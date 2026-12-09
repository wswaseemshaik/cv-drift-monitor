"""
The orchestrator — walks baseline + monitor folders, computes all signals,
compares them against thresholds, builds a DriftReport.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from .accuracy import AccuracyDelta, compare as compare_accuracy
from .features import FrameFeatures, features_for_folder, list_images
from .stats import centroid, chi_square, cosine, mean_std, percent_change


class Thresholds(BaseModel):
    brightness_delta: float = Field(25.0, description="abs Δ in mean V (0-255)")
    sharpness_delta_pct: float = Field(0.30, description="relative Δ in Laplacian variance")
    hist_chi2: float = Field(0.35, description="chi-square distance between HSV histograms")
    embedding_cosine: float = Field(0.08, description="1 - cosine between centroids")
    detection_rate_delta: float = Field(0.15, description="abs Δ in frac(frames with any detection)")
    per_class_recall_delta: float = Field(0.10, description="abs Δ in per-class recall")


@dataclass
class Metric:
    name: str
    baseline: float
    monitor: float
    delta: float
    threshold: float
    breached: bool


@dataclass
class DriftReport:
    baseline_dir: str
    monitor_dir: str
    n_baseline: int
    n_monitor: int
    embedder: str | None
    metrics: list[Metric] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)
    accuracy: AccuracyDelta | None = None

    def to_dict(self) -> dict:
        return {
            "baseline_dir": self.baseline_dir,
            "monitor_dir": self.monitor_dir,
            "n_baseline": self.n_baseline,
            "n_monitor": self.n_monitor,
            "embedder": self.embedder,
            "metrics": [m.__dict__ for m in self.metrics],
            "alerts": list(self.alerts),
            "accuracy": (
                None if self.accuracy is None else {
                    "baseline": {k: v.__dict__ for k, v in self.accuracy.baseline.items()},
                    "monitor": {k: v.__dict__ for k, v in self.accuracy.monitor.items()},
                    "delta_recall": self.accuracy.delta_recall,
                }
            ),
        }


class DriftMonitor:
    def __init__(
        self, *,
        thresholds: Thresholds | None = None,
        embedder: Literal["clip", "resnet", "none"] | None = "clip",
        max_frames: int | None = None,
    ):
        self.thresholds = thresholds or Thresholds()
        self.embedder_name = None if embedder in (None, "none") else embedder
        self.max_frames = max_frames

    # ---------- public ----------

    def run(
        self, *,
        baseline_dir: str | Path,
        monitor_dir: str | Path,
        baseline_labels: str | Path | None = None,
        monitor_labels: str | Path | None = None,
    ) -> DriftReport:
        baseline = Path(baseline_dir)
        monitor = Path(monitor_dir)

        b_feats = features_for_folder(baseline, max_frames=self.max_frames)
        m_feats = features_for_folder(monitor, max_frames=self.max_frames)

        report = DriftReport(
            baseline_dir=str(baseline), monitor_dir=str(monitor),
            n_baseline=len(b_feats), n_monitor=len(m_feats),
            embedder=self.embedder_name,
        )

        if not b_feats or not m_feats:
            report.alerts.append("empty_folder")
            return report

        self._add_brightness(report, b_feats, m_feats)
        self._add_sharpness(report, b_feats, m_feats)
        self._add_histogram(report, b_feats, m_feats)

        if self.embedder_name:
            self._add_embedding(report, baseline, monitor)

        if baseline_labels and monitor_labels:
            self._add_accuracy(report, baseline_labels, monitor_labels)

        return report

    # ---------- individual signals ----------

    def _add_brightness(self, r: DriftReport, b: list[FrameFeatures], m: list[FrameFeatures]):
        bb, _ = mean_std([f.brightness for f in b])
        mm, _ = mean_std([f.brightness for f in m])
        delta = abs(mm - bb)
        self._push(r, "brightness", bb, mm, delta, self.thresholds.brightness_delta)

    def _add_sharpness(self, r: DriftReport, b: list[FrameFeatures], m: list[FrameFeatures]):
        bb, _ = mean_std([f.sharpness for f in b])
        mm, _ = mean_std([f.sharpness for f in m])
        delta = abs(percent_change(bb, mm))
        self._push(r, "sharpness_pct", bb, mm, delta, self.thresholds.sharpness_delta_pct)

    def _add_histogram(self, r: DriftReport, b: list[FrameFeatures], m: list[FrameFeatures]):
        b_cent = centroid([f.hsv_hist for f in b])
        m_cent = centroid([f.hsv_hist for f in m])
        d = chi_square(b_cent, m_cent)
        self._push(r, "hsv_hist_chi2", 0.0, d, d, self.thresholds.hist_chi2)

    def _add_embedding(self, r: DriftReport, baseline_dir: Path, monitor_dir: Path):
        from .embed import get_embedder
        emb = get_embedder(self.embedder_name)
        b_paths = list_images(baseline_dir)[: self.max_frames or len(list_images(baseline_dir))]
        m_paths = list_images(monitor_dir)[: self.max_frames or len(list_images(monitor_dir))]
        if not b_paths or not m_paths:
            return
        b_vecs = emb.embed(b_paths)
        m_vecs = emb.embed(m_paths)
        b_cent = centroid(b_vecs)
        m_cent = centroid(m_vecs)
        dist = 1.0 - cosine(b_cent, m_cent)
        self._push(r, f"embed_{self.embedder_name}_cos_dist",
                   0.0, dist, dist, self.thresholds.embedding_cosine)

    def _add_accuracy(self, r: DriftReport, baseline_labels, monitor_labels):
        ad = compare_accuracy(Path(baseline_labels), Path(monitor_labels))
        r.accuracy = ad
        for cls, d in ad.delta_recall.items():
            if abs(d) >= self.thresholds.per_class_recall_delta:
                direction = "drop" if d < 0 else "gain"
                r.alerts.append(f"class_recall_{direction}:{cls}:{d:+.3f}")

    # ---------- helpers ----------

    def _push(self, r: DriftReport, name: str, b: float, m: float,
              delta: float, threshold: float) -> None:
        breached = delta >= threshold
        r.metrics.append(Metric(
            name=name, baseline=round(b, 4), monitor=round(m, 4),
            delta=round(delta, 4), threshold=threshold, breached=breached,
        ))
        if breached:
            r.alerts.append(f"{name}:delta={delta:.4f}>=th={threshold:.4f}")
