# Urban AQI forecasting (India, CPCB)

Forecasts each station's CPCB AQI 1 to 3 days ahead. Poor or worse means AQI over 200.

## Result
| Year | Day | MAE: LightGBM / ridge / persistence | F1: LightGBM / persistence | Recall / precision | Onset recall / precision | 80% range coverage: all days (Poor days) |
|---|---|---|---|---|---|---|
| 2025 | +1 | 19.5 / 19.9 / 20.8 | 0.77 / 0.75 | 0.76 / 0.77 | 15% / 51% | 81% (73%) |
| 2025 | +2 | 24.7 / 25.0 / 27.8 | 0.70 / 0.67 | 0.71 / 0.69 | 22% / 49% | 81% (70%) |
| 2025 | +3 | 26.8 / 27.0 / 30.9 | 0.67 / 0.63 | 0.71 / 0.64 | 28% / 45% | 81% (69%) |
| 2026 | +1 | 19.9 / 20.4 / 21.3 | 0.72 / 0.71 | 0.73 / 0.72 | 19% / 48% | 80% (68%) |
| 2026 | +2 | 25.1 / 25.6 / 28.2 | 0.65 / 0.62 | 0.68 / 0.63 | 26% / 44% | 80% (64%) |
| 2026 | +3 | 27.2 / 27.7 / 31.4 | 0.63 / 0.59 | 0.63 / 0.63 | 25% / 47% | 80% (63%) |

2025 was used to choose the model. 2026 had already been looked at, so it is not a clean test.
Most new Poor episodes are still missed. The range is less reliable on the days that matter most.

## How it works

    features known at end of day t              LightGBM (one per h)      AQI on day t+h
    AQI and pollutant lags and means      --->  predicts the change  ---> value, 80% range,
    city and state averages, calendar           in log AQI                warning, watch
    (h = 1, 2, 3)

AQI = worst sub-index of PM2.5, PM10, NO2, SO2, NH3 (24 h mean), CO and ozone (max 8 h mean), with
16 hours of data and 3 pollutants including a PM. Lead (Pb) is not in the dataset. Days are IST.

## Run
    git clone https://github.com/404rush/aqi-forecast && cd aqi-forecast
    pip install -r requirements.txt
    python test_project.py                                  # no download
    python live.py --offline --city Delhi --allow-stale     # PM2.5 demo, 58 MB download

AQI (build first: it downloads a 1.2 GB hourly file):

    python aqi.py build
    python aqi.py forecast --city Delhi --allow-stale
    python aqi.py check       # against official CPCB AQI
    python aqi.py report      # the saved results

`python aqi.py evaluate` skips folds that already have a report in `reports/`. To rerun all of them
(about 20 min on one core), delete `reports/aqi_20*.json` first.

## Web page and automation
`.github/workflows/forecast.yml` runs each day at about 07:00 IST. It tests, gets live data, builds the
page (`site.py`) and deploys it to GitHub Pages. Add these repository secrets:

- `OPENAQ_API_KEY`: required, for the PM2.5 forecast.
- `DATA_GOV_API_KEY`: optional, from data.gov.in, for the current AQI table (`now.py`).

Each run keeps its forecast as a workflow artifact for 90 days.
To compare weather features, run the `weather-experiment` workflow from the Actions tab.
The page forecasts PM2.5 only. The AQI forecast is still offline.

## Which model
On 2025, average F1 was lgbm_direct 0.7141, classifier 0.7138, ridge 0.7128, lgbm_pollutant_max 0.7116.
**There is no clear difference between them** (no significance test was run). `forecast` is pinned\nto LightGBM on AQI.
Ridge is a good simple choice.
Feature importance (gain share, days +1 to +3): distance of today from its 14-day mean is first
(37 to 51%), then season (22 to 24%). These come from the 2026-test LightGBM AQI models (trained on data
before 2025). Gain share does not show cause. The pollutant-max models show which pollutant is likely to control
the AQI (`likely_driver`); this can differ from what the direct model would imply.

## Output columns
- `category` is the band of the point forecast.
- `early_warning` uses a threshold tuned for F1, below 200. It can be True when `category` is not
  Poor. That is intended.
- `watch` is a lower threshold on the same model, for days without an early warning. About 1 in 3
  watch-only days becomes Poor (30 to 35% across test years).

Watch rule test on 2025 (onset recall / precision):

| Day | Warning only | plus 7-day mean over 200 | plus lower model threshold |
|---|---|---|---|
| +1 | 15% / 51% | 29% / 32% | 33% / 39% |
| +2 | 22% / 49% | 30% / 39% | 31% / 43% |
| +3 | 28% / 45% | 33% / 41% | 34% / 42% |

The lower model threshold was as good or better on 2025, so it replaced the 7-day mean rule.

The same comparison on 2026 (onset recall / precision): slightly less recall, better precision.

| Day | Warning plus 7-day mean rule | Warning plus model threshold rule |
|---|---|---|
| +1 | 33% / 32% | 32% / 38% |
| +2 | 35% / 38% | 33% / 41% |
| +3 | 32% / 40% | 31% / 43% |

## Data
CPCB via github.com/Vonter/india-cpcb-aqi (ODbL-1.0, attribute it).
Downloaded 27 December 2026; data ends 16 December 2026. The releases are updated in place, so a new
download can change results. SHA-256 of the raw downloaded files (the scripts re-save the daily
files, so their local copies can hash differently):

- `cpcb-hourly-air-quality.parquet` (tag `dataset`):
  `5bc59aed474b5e63f68e1b3bdaca5afdd57daf6193e21b560583ab549286bbe1`
- `cpcb-daily-air-quality.parquet` (`releases/latest`, PM2.5 input):
  `5ef674411609aefaad85850b6022c30ed036f9762c1be4fc2e3bdd3417be08fe`
- `cpcb-daily-station-aqi.parquet` (used only by `check`):
  `9116ad4a659a630af3f2f4881701f0f5bb96b73c985ff70e8f5ccc1ce285a583`

Against CPCB's official 4 p.m. AQI (851,527 station-days): correlation 0.97, mean gap 14 points,
same category 81%. The time windows differ. The file labels times UTC, but solar radiation peaks
at 12:00, so they are read as IST.

## Earlier years (walk-forward)
| Year | Day | MAE: LightGBM / ridge / persistence | F1: LightGBM / persistence | Recall / precision | Onset recall / precision | 80% range coverage: all days (Poor days) |
|---|---|---|---|---|---|---|
| 2023 | +1 | 23.1 / 24.0 / 24.3 | 0.79 / 0.78 | 0.82 / 0.76 | 24% / 47% | 81% (78%) |
| 2023 | +2 | 29.8 / 30.6 / 32.6 | 0.73 / 0.71 | 0.78 / 0.69 | 32% / 46% | 81% (76%) |
| 2023 | +3 | 32.6 / 33.4 / 36.7 | 0.71 / 0.67 | 0.76 / 0.66 | 35% / 44% | 81% (76%) |
| 2024 | +1 | 21.7 / 22.1 / 23.0 | 0.76 / 0.74 | 0.78 / 0.73 | 21% / 45% | 80% (72%) |
| 2024 | +2 | 27.4 / 27.5 / 30.3 | 0.69 / 0.67 | 0.72 / 0.66 | 24% / 46% | 81% (72%) |
| 2024 | +3 | 29.6 / 29.8 / 33.5 | 0.67 / 0.64 | 0.71 / 0.63 | 27% / 43% | 82% (72%) |

## PM2.5
    python train.py
    python live.py --offline --city Delhi --allow-stale
    export OPENAQ_API_KEY=... ; python live.py --city Delhi
    python weather.py ; python train.py --weather   # live.py uses models/weather by itself

2026 test, no weather. Warning threshold picked on 2025.

| Horizon | MAE model / persistence | Warning recall / precision | Persistence | Onset recall (precision): warning / persistence warning / 7-day mean |
|---|---|---|---|---|
| day+1 | 9.4 / 10.1 | 0.75 / 0.71 | 0.74 / 0.69 | 21% (47%) / 8% (37%) / 27% (30%) |
| day+2 | 11.8 / 13.3 | 0.67 / 0.65 | 0.67 / 0.58 | 25% (48%) / 11% (31%) / 28% (40%) |
| day+3 | 12.8 / 14.9 | 0.63 / 0.64 | 0.61 / 0.57 | 23% (51%) / 5% (31%) / 26% (42%) |

## Weather in 21 cities
From the `weather-experiment` workflow: base and weather models on identical rows.

| Horizon | MAE without / with, 2025 | Onset recall, 2025 | MAE without / with, 2026 | Onset recall, 2026 |
|---|---|---|---|---|
| day+1 | 12.19 / 11.67 | 12% / 17% | 11.76 / 10.92 | 16% / 24% |
| day+2 | 15.90 / 14.54 | 17% / 26% | 15.12 / 14.15 | 25% / 32% |
| day+3 | 17.24 / 15.58 | 14% / 30% | 16.49 / 15.65 | 22% / 37% |

Weather was adopted on the 2025 columns. The test used short-lead weather forecasts, so live gain is
probably smaller. `live.py` also saves the no-weather forecast (`pm25_base`) to measure this.

## Forecast log and scoring
Each run adds its forecast to the `forecast-log` branch. Score it when CPCB publishes later values:

    git clone -b forecast-log https://github.com/404rush/aqi-forecast ../forecast-log
    python score.py ../forecast-log/log

## Limits and future work
- The saved models, including the live PM2.5 ones, learn only from targets before 2025. 2025 sets
  early stopping, thresholds and ranges. They are not refitted on newer data.
- No live AQI. It needs hourly OpenAQ data for seven pollutants with checked units.
- Offline output is a demo because the data is old.
- The live forecast uses OpenAQ, but all tests use CPCB data. Accuracy on the live feed is not yet
  measured.
- CPCB and OpenAQ parity is untested.
- Satellite AOD, fires and static map layers are not used.

## License
Code: MIT (`LICENSE`). CPCB data, and data files derived from it in `reports/`: ODbL-1.0
(`LICENSE-DATA.md`).
