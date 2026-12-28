"""Builds _site/index.html from reports/forecast.csv and, if present, reports/current_aqi.csv."""
import json
from html import escape
import pandas as pd
from core import ROOT

# CPCB's own band colours, the visual language readers in India already know
BANDS = [("Good", "0–50", "#2e8b45", "#fff", "Little risk."),
         ("Satisfactory", "51–100", "#9dc75a", "#142117", "Sensitive people may feel minor discomfort."),
         ("Moderate", "101–200", "#f6e04b", "#2a2505", "Discomfort for people with lung or heart disease."),
         ("Poor", "201–300", "#f29a38", "#2b1600", "Most people may feel discomfort on long exposure."),
         ("Very Poor", "301–400", "#dc3b30", "#fff", "Breathing illness on long exposure."),
         ("Severe", "401–500", "#8e1f22", "#fff", "Affects healthy people; serious for those ill.")]
ORDER = [b[0] for b in BANDS]

STYLE = """<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Bricolage+Grotesque:opsz,wght@12..96,700&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light dark;--bg:#eef2f3;--panel:#fff;--ink:#16252b;--soft:#526870;--line:#cfdadd;--accent:#0d6268}
@media(prefers-color-scheme:dark){:root{--bg:#10191d;--panel:#18252a;--ink:#e6eef0;--soft:#9db3ba;--line:#2e4249;--accent:#6fc7cc}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Atkinson Hyperlegible",system-ui,sans-serif}
main{max-width:860px;margin:auto;padding:32px 18px 60px}
h1,h2{font-family:"Bricolage Grotesque",system-ui,sans-serif;line-height:1.1;text-wrap:balance}
h1{font-size:clamp(2rem,7vw,3.4rem);margin:0 0 12px}h2{font-size:1.6rem;margin:48px 0 8px}
p{max-width:66ch}.soft{color:var(--soft)}a{color:var(--accent)}
.bar{display:flex;height:44px;border-radius:6px;overflow:hidden;margin:16px 0 8px}
.key{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:.9rem;padding:0;list-style:none}
.key i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px}
input{font:inherit;width:100%;padding:12px 14px;margin:8px 0 12px;border:1px solid var(--line);border-radius:8px;background:var(--panel);color:inherit}
:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
details{background:var(--panel);border-bottom:1px solid var(--line)}
summary{cursor:pointer;padding:12px 14px;font-weight:700}summary span{font-weight:400;color:var(--soft);margin-left:8px}
.row{display:grid;grid-template-columns:1fr repeat(3,minmax(62px,96px));gap:4px;padding:6px 14px;align-items:stretch}
.row.now{grid-template-columns:1fr 110px}.name{align-self:center;overflow-wrap:anywhere}
.head{font-size:.85rem;color:var(--soft);text-align:center}
.c{border-radius:5px;text-align:center;padding:5px 2px;line-height:1.2}.c b{display:block;font-size:1.15rem}.c small{display:block;font-size:.72rem}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%}td,th{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left}
ol li{margin-bottom:8px;max-width:62ch}.note{border-left:4px solid #f29a38;padding:2px 14px}
</style>"""

SCRIPT = """<script>
q.oninput=()=>{const s=q.value.trim().toLowerCase();
for(const d of document.querySelectorAll('details')){let n=0;
for(const r of d.querySelectorAll('[data-s]')){r.hidden=!r.dataset.s.includes(s);n+=!r.hidden}
d.hidden=!n;d.open=!!s&&n>0}}
</script>"""

def chip(category, number, note=""):
    _, _, bg, fg, _ = BANDS[ORDER.index(category)]
    return (f'<div class="c" style="background:{bg};color:{fg}"><b>{number:.0f}</b>'
            f"<small>{category}</small>{f'<small><b>{note}</b></small>' if note else ''}</div>")

def cities(df, station, rows, head=""):
    out = []
    for city, g in df.groupby("city"):
        worst = max(g.category, key=ORDER.index)
        body = "".join(rows(str(name), s, f'data-s="{escape(f"{city} {name}".lower())}"')
                       for name, s in g.groupby(station))
        out.append(f"<details><summary>{escape(str(city))}<span>{g[station].nunique()} stations, "
                   f"highest: {worst}</span></summary>{head}{body}</details>")
    return "".join(out)

def forecast_section(f):
    f = f.assign(target_date=pd.to_datetime(f.target_date))
    days = sorted(f.target_date.unique())[:3]
    first = f[f.target_date == days[0]]
    share = first.category.value_counts()
    bad = int(sum(share.get(c, 0) for c in ORDER[3:]))
    bar = "".join(f'<div style="flex:{share[b[0]]};background:{b[2]}" title="{b[0]}: {share[b[0]]}"></div>'
                  for b in BANDS if b[0] in share)
    key = "".join(f'<li><i style="background:{b[2]}"></i>{b[0]} {share[b[0]]}</li>'
                  for b in BANDS if b[0] in share)
    head = ('<div class="row head"><span></span>' +
            "".join(f"<span>{pd.Timestamp(d):%a %d %b}</span>" for d in days) + "</div>")
    def rows(name, s, attr):
        by = {r.target_date: r for r in s.itertuples()}
        cells = "".join(chip(by[d].category, by[d].pm25, "Warning" if by[d].early_warning else "")
                        if d in by else "<div></div>" for d in days)
        return f'<div class="row" {attr}><span class="name">{escape(name)}</span>{cells}</div>'
    return (f"<h2>{bad} of {len(first)} stations forecast Poor or worse on "
            f"{pd.Timestamp(days[0]):%d %B}</h2>"
            f'<div class="bar" role="img" aria-label="Stations by category">{bar}</div><ul class="key">{key}</ul>'
            "<p>Numbers are forecast daily PM2.5 in µg/m³. Colours show the CPCB band for PM2.5. "
            "<b>Warning</b> is an early flag that can appear before the number reaches Poor.</p>"
            + cities(f, "name", rows, head))

def current_section(c):
    def rows(name, s, attr):
        r = s.iloc[0]
        return (f'<div class="row now" {attr}><span class="name">{escape(name)}<br><small class="soft">'
                f"Main pollutant {escape(str(r.main_pollutant))}, {escape(str(r.updated))} IST</small></span>"
                f"{chip(r.category, r.aqi)}</div>")
    return ("<h2>AQI now</h2><p>Measured by CPCB monitors across all reported pollutants. "
            "This is not a forecast.</p>" + cities(c, "station", rows))

def trust_section():
    path = ROOT / "models/meta.json"
    if not path.exists():
        return ""
    rows = "".join(
        f"<tr><td>{h.replace('day+', '')}</td><td>{r['model_alert']['mae']:.1f}</td>"
        f"<td>{r['persistence']['mae']:.1f}</td><td>{r['model_alert']['recall']:.0%}</td>"
        f"<td>{r['model_alert']['precision']:.0%}</td><td>{r['model_alert']['onset_recall']:.0%}</td></tr>"
        for h, r in json.loads(path.read_text())["results"].items())
    return ('<h2>How far to trust it</h2><p class="note"><b>It misses most new Poor episodes.</b> '
            "Do not use it as your only warning.</p><p>Tested on 2026 data the model did not train on. "
            "Error is the average miss in µg/m³; lower is better.</p><div class=\"scroll\"><table><tr>"
            "<th>Days ahead</th><th>Model error</th><th>“Same as today” error</th><th>Poor days caught</th>"
            f"<th>Warnings that were right</th><th>New episodes caught</th></tr>{rows}</table></div>")

def build(forecast, current=None, now=None):
    now = now or pd.Timestamp.now(tz="Asia/Kolkata")
    data_day = pd.to_datetime(forecast.target_date).min() - pd.Timedelta(days=1)
    old = (now.tz_localize(None).normalize() - data_day).days > 2
    guide = "".join(f'<tr><td>{chip_label(b)}</td><td>{b[1]}</td><td>{b[4]}</td></tr>' for b in BANDS)
    return ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>India air quality forecast</title>{STYLE}<main>"
            "<h1>Will the air be bad in the next three days?</h1>"
            "<p>A research forecast of fine particle pollution (PM2.5) at India’s government monitoring "
            "stations. PM2.5 particles are small enough to reach deep into the lungs.</p>"
            f'<p class="soft">Built {now:%d %B %Y, %H:%M} IST from data up to {data_day:%d %B %Y}.</p>'
            + ('<p class="note"><b>Old data.</b> This is a demonstration, not a current forecast.</p>' if old else "")
            + '<input id="q" type="search" placeholder="Search your city or station" aria-label="Search city or station">'
            + forecast_section(forecast)
            + (current_section(current) if current is not None else "")
            + "<h2>What the colours mean</h2><p>India’s Air Quality Index bands.</p>"
            f'<div class="scroll"><table><tr><th>Band</th><th>Index</th><th>Health effect</th></tr>{guide}</table></div>'
            "<h2>How the forecast works</h2><ol><li>It reads each station’s recent PM2.5 and PM10.</li>"
            "<li>It compares them with the past two weeks, nearby stations and the season.</li>"
            "<li>A separate machine learning model (LightGBM) estimates each of the next three days.</li></ol>"
            "<p>It does not yet use weather or fire data.</p>"
            + trust_section()
            + '<p class="soft">Data: CPCB (ODbL), OpenAQ, data.gov.in. Not health advice. '
            '<a href="https://github.com/404rush/aqi-forecast">Source code and method</a></p></main>' + SCRIPT)

def chip_label(b):
    return f'<span class="c" style="display:inline-block;padding:3px 10px;background:{b[2]};color:{b[3]}">{b[0]}</span>'

if __name__ == "__main__":
    cur = ROOT / "reports/current_aqi.csv"
    out = ROOT / "_site"
    out.mkdir(exist_ok=True)
    (out / "index.html").write_text(build(pd.read_csv(ROOT / "reports/forecast.csv"),
                                          pd.read_csv(cur) if cur.exists() else None), encoding="utf-8")
