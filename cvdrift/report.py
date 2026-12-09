"""HTML dashboard rendering from a DriftReport."""

from __future__ import annotations

import json
from pathlib import Path

from jinja2 import Template

from .monitor import DriftReport


DASHBOARD = Template(r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>cv-drift-monitor · report</title>
<style>
  :root {
    --bg: #0f1115; --card: #171a21; --border: #262a33;
    --text: #e6e8ed; --muted: #8a8f9c; --accent: #5fb8ff; --ok: #7cd992; --bad: #ff6e6e;
  }
  * { box-sizing: border-box; }
  body { background: var(--bg); color: var(--text); font-family: -apple-system, system-ui, sans-serif;
         margin: 0; padding: 40px; line-height: 1.5; }
  h1 { font-size: 26px; margin-bottom: 4px; }
  .meta { color: var(--muted); font-size: 13px; margin-bottom: 30px; }
  .meta code { color: var(--accent); }
  .alerts { background: var(--card); border: 1px solid var(--border); border-radius: 8px;
            padding: 16px 20px; margin-bottom: 24px; }
  .alerts h2 { color: var(--bad); font-size: 14px; margin-bottom: 10px; letter-spacing: 1px; text-transform: uppercase; }
  .alerts.none h2 { color: var(--ok); }
  .alerts ul { margin: 0; padding-left: 20px; }
  .alerts li { font-family: 'SF Mono', Menlo, monospace; font-size: 13px; color: var(--muted); }
  table { border-collapse: collapse; width: 100%; background: var(--card); border: 1px solid var(--border);
          border-radius: 8px; overflow: hidden; margin-bottom: 24px; }
  th, td { padding: 10px 14px; text-align: left; border-bottom: 1px solid var(--border);
           font-size: 13px; }
  th { background: #11141a; color: var(--muted); font-weight: 600; text-transform: uppercase;
       font-size: 11px; letter-spacing: 1px; }
  tr:last-child td { border-bottom: none; }
  .num { font-family: 'SF Mono', Menlo, monospace; font-variant-numeric: tabular-nums; }
  .ok { color: var(--ok); }
  .bad { color: var(--bad); font-weight: 600; }
  h2.section { font-size: 15px; color: var(--accent); margin: 20px 0 10px; text-transform: uppercase;
               letter-spacing: 1.5px; }
</style>
</head>
<body>
  <h1>cv-drift-monitor · drift report</h1>
  <div class="meta">
    baseline: <code>{{ r.baseline_dir }}</code> ({{ r.n_baseline }} frames) ·
    monitor: <code>{{ r.monitor_dir }}</code> ({{ r.n_monitor }} frames) ·
    embedder: <code>{{ r.embedder or "none" }}</code>
  </div>

  <div class="alerts {% if not r.alerts %}none{% endif %}">
    <h2>{% if r.alerts %}{{ r.alerts|length }} alert(s){% else %}no alerts — all clear{% endif %}</h2>
    {% if r.alerts %}
    <ul>
      {% for a in r.alerts %}<li>{{ a }}</li>{% endfor %}
    </ul>
    {% endif %}
  </div>

  <h2 class="section">metrics</h2>
  <table>
    <tr><th>Metric</th><th>Baseline</th><th>Monitor</th><th>Delta</th><th>Threshold</th><th>Status</th></tr>
    {% for m in r.metrics %}
    <tr>
      <td>{{ m.name }}</td>
      <td class="num">{{ "%.4f"|format(m.baseline) }}</td>
      <td class="num">{{ "%.4f"|format(m.monitor) }}</td>
      <td class="num">{{ "%.4f"|format(m.delta) }}</td>
      <td class="num">{{ "%.4f"|format(m.threshold) }}</td>
      <td class="{% if m.breached %}bad{% else %}ok{% endif %}">
        {{ "BREACH" if m.breached else "ok" }}
      </td>
    </tr>
    {% endfor %}
  </table>

  {% if r.accuracy %}
  <h2 class="section">per-class accuracy</h2>
  <table>
    <tr><th>Class</th><th>Baseline support</th><th>Baseline recall</th>
        <th>Monitor support</th><th>Monitor recall</th><th>Δ recall</th></tr>
    {% for cls, d in r.accuracy.delta_recall.items() %}
    {% set b = r.accuracy.baseline.get(cls) %}
    {% set m = r.accuracy.monitor.get(cls) %}
    <tr>
      <td>{{ cls }}</td>
      <td class="num">{{ b.support if b else 0 }}</td>
      <td class="num">{{ "%.3f"|format(b.recall if b else 0) }}</td>
      <td class="num">{{ m.support if m else 0 }}</td>
      <td class="num">{{ "%.3f"|format(m.recall if m else 0) }}</td>
      <td class="num {% if d < -0.05 %}bad{% elif d > 0.05 %}ok{% endif %}">
        {{ "%+.3f"|format(d) }}
      </td>
    </tr>
    {% endfor %}
  </table>
  {% endif %}
</body>
</html>
""")


def write_report(report: DriftReport, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # JSON
    (out_dir / "report.json").write_text(json.dumps(report.to_dict(), indent=2, default=str))
    # HTML
    r = report.to_dict()
    # convert nested accuracy dicts back into attribute-accessible shapes for jinja
    class _Obj:
        def __init__(self, d): self.__dict__.update(d)
        def get(self, k, default=None): return self.__dict__.get(k, default)
    if r["accuracy"]:
        acc = r["accuracy"]
        r["accuracy"] = _Obj({
            "baseline": {k: _Obj(v) for k, v in acc["baseline"].items()},
            "monitor": {k: _Obj(v) for k, v in acc["monitor"].items()},
            "delta_recall": acc["delta_recall"],
        })
    r["metrics"] = [_Obj(m) for m in r["metrics"]]
    html = DASHBOARD.render(r=_Obj(r))
    out = out_dir / "report.html"
    out.write_text(html)
    return out
