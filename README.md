# Urban PM2.5 / AQI forecasting

Time series framed as supervised regression: features known at the end of day t, label = daily mean PM2.5 at t+h (h = 1, 2, 3), one LightGBM model per h. It predicts the change in log PM2.5 from today.

## Run
    pip install -r requirements.txt
    python test_project.py
    python train.py                          # base models, no keys needed
    python live.py --offline --city Delhi --allow-stale   # demo from old data
    export OPENAQ_API_KEY=...
    python live.py --city Delhi              # live
    python weather.py                        # optional weather history
    python train.py --weather                # writes models/weather and models/base_same_rows
    python live.py --city Delhi --weather

--refresh downloads the CPCB file again. Data older than 2 days stops the run.
Day+1 is the day after the last day of data. In a live run that is normally today.

## Results (test: 2026 to 16 December, no weather)
The alert column uses a PM2.5 threshold picked for best F1 on 2025 (about 82 to 85).
Onset = days where today is not Poor but the target day is.

| Horizon | MAE model / persistence | Alert recall / precision | Same, persistence | Onset recall: forecast over 90 / alert / persistence alert / 7-day mean |
|---|---|---|---|---|
| day+1 | 9.4 / 10.1 | 0.75 / 0.71 | 0.74 / 0.69 | 9% / 21% / 8% / 27% |
| day+2 | 11.8 / 13.3 | 0.67 / 0.65 | 0.67 / 0.58 | 12% / 25% / 11% / 28% |
| day+3 | 12.8 / 14.9 | 0.63 / 0.64 | 0.61 / 0.57 | 14% / 23% / 5% / 26% |

**Most new bad-air episodes are still missed.** The 7-day mean catches more onsets than the
model, with lower onset precision. Judge new features by onset recall and precision, not only MAE.
The 80% interval (from 2025 errors) covered 81% of 2026 values.

## Limits
- Category and sub-index are PM2.5 only. Official AQI is the worst of several pollutants.
- weather.py and the OpenAQ path were not run against the real APIs. The weather training path was run only on random data.
- Parity between CPCB and OpenAQ values is untested. In live runs, city and state averages use only matched stations, unlike training.
- Stations are matched by name including agency. Check the printed match count.
- The CPCB file's day boundary (IST or UTC) is unverified.
- Historical Forecast weather has a short lead time, so weather scores look better than live at ALL horizons. Open-Meteo's Previous Runs API fixes this.
- 2025 is used for early stopping, the interval and the alert threshold.

## Next, in order of likely payoff
1. Weather (boundary layer height, wind).
2. FIRMS fire counts upwind, for October and November in the north.
3. Station coordinates from OpenAQ, then neighbouring-station features.
4. VIIRS AOD, mainly to forecast places with no monitor. Static layers (population, roads, land cover) belong there too.

Data: CPCB via github.com/Vonter/india-cpcb-aqi (ODbL-1.0).
