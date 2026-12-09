from pathlib import Path

from cvdrift.monitor import DriftMonitor, Thresholds


EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_monitor_catches_known_drift_without_embedder():
    mon = DriftMonitor(embedder="none", thresholds=Thresholds())
    report = mon.run(
        baseline_dir=EXAMPLES / "baseline",
        monitor_dir=EXAMPLES / "monitor",
    )
    assert report.n_baseline == 12
    assert report.n_monitor == 12
    names = {m.name for m in report.metrics}
    assert "brightness" in names
    assert "sharpness_pct" in names
    assert "hsv_hist_chi2" in names
    # the synthetic monitor is dimmer + blurred — at least one breach expected
    assert any(m.breached for m in report.metrics)


def test_monitor_with_labels_picks_up_class_drops():
    mon = DriftMonitor(embedder="none")
    report = mon.run(
        baseline_dir=EXAMPLES / "baseline",
        monitor_dir=EXAMPLES / "monitor",
        baseline_labels=EXAMPLES / "baseline_labels.json",
        monitor_labels=EXAMPLES / "monitor_labels.json",
    )
    assert report.accuracy is not None
    assert any(a.startswith("class_recall_drop") for a in report.alerts)
