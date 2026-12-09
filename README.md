# cv-drift-monitor

A small tool for **detecting distribution drift in computer-vision production pipelines**.

Point it at a baseline folder of frames and a monitoring folder (incoming production frames). It computes feature-level and embedding-level drift, flags when a metric breaches its threshold, and emits a JSON report + static HTML dashboard.

Written after four months of babysitting a fine-tuned YOLO deployment and watching what actually goes wrong. Most "drift" in CV ops isn't dataset shift in the textbook sense — it's a camera getting bumped, a new light rig installed, a cleaning crew moving a shelf. Most of this tool is about surfacing those changes before they silently tank your detector's accuracy.

## What it catches

| Signal              | What it measures                                                | Why it matters                                   |
|---------------------|------------------------------------------------------------------|--------------------------------------------------|
| Mean brightness Δ   | Change in per-frame mean V channel                               | Light rig changed, time-of-day pattern shifted   |
| Mean sharpness Δ    | Change in Laplacian variance                                     | Camera out of focus, lens dirty                  |
| Colour histogram Δ  | Chi-square distance between HSV histograms                       | Scene composition shifted                        |
| Embedding drift     | Centroid cosine shift in CLIP (or ResNet) embedding space        | Semantic scene shift beyond raw pixels           |
| Per-class accuracy  | If labels/predictions are provided, Δ in class recall            | The thing you actually care about                |
| Detection rate      | Fraction of frames with ≥1 detection                             | Camera stopped seeing things it used to          |

Each signal has a configurable threshold. A run writes a JSON report with every metric + which thresholds breached, plus an HTML dashboard with sparklines and side-by-side example frames.

## Quick start

```bash
pip install -r requirements.txt

# baseline = frames you trust (e.g. a known-good day)
# monitor  = recent frames from production
python -m cvdrift.cli check \
  --baseline ./examples/baseline \
  --monitor  ./examples/monitor \
  --out      ./runs/latest \
  --embedder clip

# open the dashboard
open runs/latest/report.html
```

Or as a library:

```python
from cvdrift import DriftMonitor, Thresholds

mon = DriftMonitor(embedder="clip", thresholds=Thresholds(
    brightness_delta=25,     # V channel 0-255
    sharpness_delta_pct=0.30,
    hist_chi2=0.35,
    embedding_cosine=0.08,
))
report = mon.run(baseline_dir="./baseline", monitor_dir="./monitor")
print(report.alerts)
```

## Why this instead of just "monitor accuracy"

Production CV deployments often don't have labels on live frames. You can't compute accuracy without a label stream. This tool gives you **unlabeled, cheap signals** that are early-warning indicators of accuracy drops. Labels are supported but optional.

In our team's experience, 70%+ of "the model got worse" incidents were actually environmental changes caught here, not model issues. Having these metrics before you retrain saves a lot of wasted retraining cycles.

## Architecture

```
cvdrift/
├── features.py     # brightness / sharpness / histogram per frame
├── embed.py        # CLIP (default) or ResNet-18 embedding with lazy load
├── stats.py        # centroid, variance, chi-square, cosine helpers
├── accuracy.py     # optional labeled-accuracy comparison
├── monitor.py      # orchestrates a run → DriftReport
├── report.py       # HTML dashboard rendering
└── cli.py          # typer CLI
```

## Design notes

- **Default embedder is CLIP ViT-B/32**, hosted via `open_clip`. It's small (~150M params) and gives semantically meaningful scene embeddings. ResNet-18 is offered as a lightweight fallback.
- **Histograms are HSV, not RGB**. HSV separates lighting from content, which matches what we actually want to flag separately.
- **Thresholds have sensible defaults** but are site-specific in practice. The dashboard shows metric distributions so you can calibrate.
- **Scoped to detection-style pipelines**. Not a general-purpose drift tool — the metrics are picked for scene-monitoring use cases. Classification-only pipelines would want different signals.

## What's deliberately NOT in here

- **No online drift detection.** This is a batch tool. Sliding-window streaming drift (ADWIN / Page-Hinkley style) is a different problem and belongs in its own tool.
- **No automatic retraining.** The output is alerts + numbers; what you do with them is a workflow concern.
- **No model-specific hooks.** The tool only needs frames; if you give it detections alongside, it uses them, but it doesn't couple to any particular detector.

## License

MIT — see [LICENSE](LICENSE).
