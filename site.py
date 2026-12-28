from pathlib import Path
import pandas as pd

df = pd.read_csv("reports/forecast.csv")
now = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%d %b %Y %H:%M IST")
Path("_site").mkdir(exist_ok=True)
Path("_site/index.html").write_text(
    '<meta charset="utf-8"><meta name="viewport" content="width=device-width">'
    f"<title>PM2.5 forecast</title><h1>PM2.5 forecast</h1><p>Updated {now}. "
    "Data: CPCB (ODbL), OpenAQ.</p>"
    f'<div style="overflow-x:auto">{df.to_html(index=False)}</div>',
    encoding="utf-8")
