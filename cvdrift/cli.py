"""CLI: python -m cvdrift.cli check ..."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .monitor import DriftMonitor, Thresholds
from .report import write_report


app = typer.Typer(help="Detect distribution drift in CV production pipelines.", no_args_is_help=True)
console = Console()


@app.command("check")
def cmd_check(
    baseline: Path = typer.Option(..., help="folder of baseline frames"),
    monitor: Path = typer.Option(..., help="folder of production/monitor frames"),
    out: Path = typer.Option(Path("drift_run"), help="output directory for report"),
    embedder: str = typer.Option("clip", help="clip | resnet | none"),
    baseline_labels: Path = typer.Option(None, help="optional baseline labels json"),
    monitor_labels: Path = typer.Option(None, help="optional monitor labels json"),
    brightness_delta: float = typer.Option(25.0),
    sharpness_delta_pct: float = typer.Option(0.30),
    hist_chi2: float = typer.Option(0.35),
    embedding_cosine: float = typer.Option(0.08),
    per_class_recall_delta: float = typer.Option(0.10),
    max_frames: int = typer.Option(None, help="cap number of frames per folder"),
):
    """Run drift check, write JSON + HTML report."""
    th = Thresholds(
        brightness_delta=brightness_delta,
        sharpness_delta_pct=sharpness_delta_pct,
        hist_chi2=hist_chi2,
        embedding_cosine=embedding_cosine,
        per_class_recall_delta=per_class_recall_delta,
    )
    mon = DriftMonitor(thresholds=th, embedder=embedder, max_frames=max_frames)
    report = mon.run(
        baseline_dir=baseline, monitor_dir=monitor,
        baseline_labels=baseline_labels, monitor_labels=monitor_labels,
    )
    html = write_report(report, out)

    t = Table("metric", "baseline", "monitor", "delta", "threshold", "status")
    for m in report.metrics:
        status = "[red]BREACH[/red]" if m.breached else "[green]ok[/green]"
        t.add_row(m.name, f"{m.baseline:.4f}", f"{m.monitor:.4f}",
                  f"{m.delta:.4f}", f"{m.threshold:.4f}", status)
    console.print(t)

    if report.alerts:
        console.print(f"[red]{len(report.alerts)} alert(s):[/red]")
        for a in report.alerts:
            console.print(f"  · {a}")
    else:
        console.print("[green]no alerts — all clear[/green]")

    console.print(f"\nreport: {html}")


if __name__ == "__main__":
    app()
