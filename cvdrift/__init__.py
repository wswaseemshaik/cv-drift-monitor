"""cvdrift: distribution drift detection for CV pipelines."""

from .monitor import DriftMonitor, DriftReport, Thresholds

__version__ = "0.1.0"
__all__ = ["DriftMonitor", "DriftReport", "Thresholds"]
