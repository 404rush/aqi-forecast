"""python train.py [--weather]   Time-ordered split, one model per horizon."""
import argparse, json
import numpy as np
import pandas as pd
import lightgbm as lgb
from core import *

VAL, TEST = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01")

def scores(y, p):
    bad, flag = y > 90, p > 90          # "Poor" or worse
    hit = (bad & flag).sum()
    return dict(mae=np.abs(y - p).mean(), rmse=np.sqrt(((y - p) ** 2).mean()),
                category_acc=(category(y) == category(p)).mean(),
                poor_recall=hit / max(bad.sum(), 1), poor_precision=hit / max(flag.sum(), 1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weather", action="store_true")
    use_wx = ap.parse_args().weather
    wx = pd.read_parquet(ROOT / "data/weather.parquet") if use_wx else None
    d = features(clean(load_history()))
    cols, results, rows = columns(use_wx), {}, []
    (ROOT / "models").mkdir(exist_ok=True); (ROOT / "reports").mkdir(exist_ok=True)

    for h in HORIZONS:
        x = frame(d, h, wx).dropna(subset=["y", "lag0"])
        if use_wx:
            x = x.dropna(subset=["tgt_wind"])
        x["z"] = np.log1p(x.y) - x.lag0              # predict the CHANGE from today
        tr = x[x.target_date < VAL]
        va = x[(x.date >= VAL) & (x.target_date < TEST)]
        te = x[x.date >= TEST]
        model = lgb.train(
            dict(objective="l1", learning_rate=0.03, num_leaves=63, min_data_in_leaf=200,
                 feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5,
                 seed=42, verbosity=-1),
            lgb.Dataset(tr[cols], tr.z), 3000,
            valid_sets=[lgb.Dataset(va[cols], va.z)],
            callbacks=[lgb.early_stopping(100, verbose=False)])
        model.save_model(ROOT / f"models/h{h}.txt")

        pred = np.expm1(te.lag0 + model.predict(te[cols])).clip(0)
        err_va = np.log1p(va.y) - (va.lag0 + model.predict(va[cols]))
        winter = te.date.dt.month.isin([1, 2, 10, 11, 12])
        results[f"day+{h}"] = {
            "n_train": len(tr), "n_test": len(te),
            "model": scores(te.y, pred),
            "persistence": scores(te.y, np.expm1(te.lag0)),
            "mean7": scores(te.y, np.expm1(te.mean7.fillna(te.lag0))),
            "model_winter": scores(te.y[winter], pred[winter]),
            "persistence_winter": scores(te.y[winter], np.expm1(te.lag0[winter])),
            # 80% interval from validation-year errors, in log space
            "interval": [float(err_va.quantile(.1)), float(err_va.quantile(.9))]}
        lo, hi = results[f"day+{h}"]["interval"]
        cover = ((te.y >= np.expm1(np.log1p(pred) + lo)) & (te.y <= np.expm1(np.log1p(pred) + hi))).mean()
        results[f"day+{h}"]["interval_coverage"] = float(cover)
        rows.append(te[["station", "city", "date", "target_date", "y"]].assign(h=h, pred=pred))

    pd.concat(rows).to_csv(ROOT / "reports/test_predictions.csv.gz", index=False)
    meta = {"weather": use_wx, "columns": cols, "results": results}
    (ROOT / "models/meta.json").write_text(json.dumps(meta, indent=2, default=float))
    for k, r in results.items():
        print(k, f"coverage={r['interval_coverage']:.2f}")
        print(pd.DataFrame({m: r[m] for m in ("model", "persistence", "mean7",
              "model_winter", "persistence_winter")}).T.round(3).to_string())

if __name__ == "__main__":
    main()
