# Urban PM2.5 / AQI forecasting

Time series framed as supervised regression: features known at the end of day t, label = daily mean PM2.5 at t+h (h = 1, 2, 3), one LightGBM model per h. It predicts the change in log PM2.5 from today.

## Run
    pip install -r requirements.txt
    python test_project.py
    python train.py                          # about 90 s, no keys needed
    python live.py --offline --city Delhi    # from the last day in the CPCB file
    export OPENAQ_API_KEY=...
    python live.py --city Delhi              # live
    python weather.py                        # optional: weather history (slow for all cities)
    python train.py --weather                # then retrain; test on the same dates before trusting it

Day+1 is the day after the last complete day of data. In a live run that is normally TODAY.
To refresh the history, delete data/cpcb_daily.parquet (it is downloaded again).

## Results (test: origin dates from 2026-01-01, data to 2026-12-16, no weather)
| Horizon | MAE model | MAE persistence | Poor+ recall model / persistence | Poor+ precision model / persistence |
|---|---|---|---|---|
| day+1 | 9.4 | 10.1 | 0.68 / 0.72 | 0.78 / 0.71 |
| day+2 | 11.8 | 13.3 | 0.58 / 0.63 | 0.72 / 0.62 |
| day+3 | 12.8 | 14.9 | 0.55 / 0.59 | 0.70 / 0.58 |

MAE is in ug/m3. The 80% interval (from 2025 errors) covered 81% of 2026 values.
Training: targets before 2025. Validation (early stopping, interval): 2025.

## Limits
- Category and sub-index are PM2.5 only. Official AQI is the worst of several pollutants.
- The model misses more Poor-or-worse days than persistence does. For alerts, pick a lower threshold on the 2025 data or train a quantile model.
- weather.py and the OpenAQ path were not run against the real APIs.
- OpenAQ stations are matched to CPCB by name. Check the match count and compare overlapping days.
- The CPCB file's day boundary (IST or UTC) is unverified. Check it against the hourly file before trusting the weather join.
- Historical Forecast weather is short lead time, so day+3 weather scores will look slightly better than live. Open-Meteo's Previous Runs API fixes this.
- The test set is stations with a reading on the origin day; rows with a missing target are dropped.

## Next, in order of likely payoff
1. Weather (boundary layer height, wind).
2. FIRMS fire counts upwind, for October and November in the north.
3. Station coordinates from OpenAQ, then neighbouring-station features.
4. VIIRS AOD, mainly to forecast places with no monitor. Static layers (population, roads, land cover) belong there too.

Data: CPCB via github.com/Vonter/india-cpcb-aqi (ODbL-1.0).
