"""Builds the self-contained interactive HTML dashboard (docs/dashboard.html) by inlining
dashboard_data.json into a template. Keeping this separate from export_dashboard_data.py
means the dashboard can be rebuilt instantly after re-running the model."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
data = json.loads((ROOT / "outputs" / "dashboard_data.json").read_text())
data_json = json.dumps(data)

template = (ROOT / "src" / "dashboard_template.html").read_text()
html = template.replace("__DASHBOARD_DATA__", data_json)

out = ROOT / "docs" / "dashboard.html"
out.write_text(html)
print("Wrote", out, "-", len(html), "bytes")
