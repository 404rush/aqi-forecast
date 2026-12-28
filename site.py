"""Builds _site/index.html from reports/forecast.csv and, if present, reports/current_aqi.csv."""
from pathlib import Path
import pandas as pd
from core import ROOT

STYLE = """<style>:root{color-scheme:light dark}body{font:15px system-ui,sans-serif;margin:16px}
table{border-collapse:collapse}td,th{border:1px solid #8886;padding:4px 8px;text-align:left}
.wrap{overflow:auto;max-height:70vh}th{position:sticky;top:0;background:Canvas}
input{font:inherit;padding:6px;margin:8px 0;width:min(320px,100%)}</style>"""
SCRIPT = """<script>q.oninput=()=>{const s=q.value.toLowerCase();
for(const r of document.querySelectorAll('tbody tr'))r.hidden=!r.textContent.toLowerCase().includes(s)}</script>"""

def table(df):
    return f'<div class="wrap">{df.to_html(index=False, border=0)}</div>'

def build(forecast, current=None, now=None):
    now = now or pd.Timestamp.now(tz="Asia/Kolkata")
    html = ('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f"<title>India air quality</title>{STYLE}<h1>India air quality</h1>"
            f"<p>Page built {now:%d %b %Y %H:%M} IST. Research project, not health advice.</p>"
            '<input id="q" placeholder="Filter by city or station">')
    if current is not None:
        html += "<h2>AQI now (all pollutants, measured)</h2>" + table(current)
    html += ("<h2>PM2.5 forecast (µg/m³)</h2><p>This forecasts PM2.5 only, not the full AQI. "
             "It misses most new Poor episodes. early_warning can be True below the Poor band.</p>"
             + table(forecast))
    return html + "<p>Data: CPCB (ODbL), OpenAQ, data.gov.in.</p>" + SCRIPT

if __name__ == "__main__":
    cur = ROOT / "reports/current_aqi.csv"
    out = ROOT / "_site"
    out.mkdir(exist_ok=True)
    (out / "index.html").write_text(build(pd.read_csv(ROOT / "reports/forecast.csv"),
                                          pd.read_csv(cur) if cur.exists() else None), encoding="utf-8")
