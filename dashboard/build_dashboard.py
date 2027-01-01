"""Builds inspector_dashboard.html (one self-contained file) from dashboard_data.json.
Run the notebook first, then:  python dashboard/build_dashboard.py
"""
from pathlib import Path

here = Path(__file__).resolve().parent
data = (here / "dashboard_data.json").read_text(encoding="utf-8")
model_js = (here / "meter_model.js").read_text(encoding="utf-8")
html = (here / "template.html").read_text(encoding="utf-8")
html = html.replace("/*DATA*/", data.replace("</", "<\\/"))     # keep the JSON safe inside <script>
html = html.replace("/*MODEL_JS*/", model_js)
html = html.replace("/*THREE_JS*/", (here / "three.bundle.js").read_text(encoding="utf-8"))
html = html.replace("/*SCENE_JS*/", (here / "scene3d.js").read_text(encoding="utf-8"))
out = here / "inspector_dashboard.html"
out.write_text(html, encoding="utf-8")
print(f"Wrote {out} ({out.stat().st_size / 1e3:.0f} KB). Open it in any browser; it works offline.")
