"""Prints base vs weather on identical rows. Decide with the 2025 rows."""
import json
from core import ROOT

print("| Run | Horizon | Year | MAE | Recall | Precision | Onset recall | Onset precision |")
print("|---|---|---|---|---|---|---|---|")
for year, key in (("2025 (choose)", "val_alert"), ("2026 (seen before)", "model_alert")):
    for run in ("base_same_rows", "weather"):
        res = json.loads((ROOT / f"models/{run}/meta.json").read_text())["results"]
        for h, r in res.items():
            m = r[key]
            print(f"| {run} | {h} | {year} | {m['mae']:.2f} | {m['recall']:.2f} | "
                  f"{m['precision']:.2f} | {m['onset_recall']:.2f} | {m['onset_precision']:.2f} |")
