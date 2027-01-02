# Urban air quality forecasting (India)

Forecasts air pollution at Indian monitor stations 1 to 3 days ahead, from government (CPCB) data.
It treats a time series as a supervised learning task: what was known on day t predicts day t+h.

**Live page: https://404rush.github.io/aqi-forecast/**

**Result:** on 2026 test data, PM2.5 error is 7% (day 1) to 14% (day 3) lower than "same as today".
Most new bad-air episodes are still missed.

![The forecast page, showing the run of 1 January 2027](docs/page.png)

| Part | What it forecasts | Runs |
|---|---|---|
| PM2.5 | Daily mean PM2.5, with range and warning | Every day on GitHub Actions |
| AQI | CPCB Air Quality Index (7 pollutants) | Offline only |
| AQI now (on the page) | Measured AQI from data.gov.in, **not a forecast** | Every day, if the key is set |

This is a research project, not a health warning system. It misses most new bad-air episodes.

## How it works

```mermaid
flowchart TB
    subgraph TRAIN["Training (by hand)"]
        H[("CPCB history")] --> F1["Clean and build features<br>core.py / aqi.py"]
        F1 --> T["Train and test<br>train.py / aqi.py"]
        T --> M[("Saved models<br>and scores")]
    end

    subgraph DAILY["Daily run, 07:00 IST (GitHub Actions)"]
        O["OpenAQ<br>recent PM2.5 and PM10"] --> F2["Clean and build the same features<br>core.py"]
        F2 --> P["Forecast day 1 to 3<br>live.py"]
        W["Open-Meteo<br>weather, 21 cities"] --> P
        P --> S["Build page<br>site.py"]
        G["data.gov.in<br>current AQI, optional"] --> N["now.py"]
        N --> S
        S --> WEB(["Web page on GitHub Pages"])
        P --> LOG[("forecast-log branch")]
    end

    M --> P
    LOG --> SC["score.py (run by hand)"]
    LATER[("CPCB values<br>published later")] --> SC
```

- One row is one station on one day. Inputs are recent values, 3, 7 and 14 day means, city and state
  means and the season. AQI models also use the other pollutants.
- One LightGBM model per horizon predicts the change in log value from today.
- Splits follow time, so the future never helps to predict the past.

**Tech stack:** Python 3.12, pandas, NumPy, PyArrow, LightGBM, requests, GitHub Actions and Pages.

## Quick start
    git clone https://github.com/404rush/aqi-forecast && cd aqi-forecast
    pip install -r requirements.txt
    python test_project.py                                   # no download
    python live.py --offline --city Delhi --allow-stale      # PM2.5 demo, 58 MB download
    export OPENAQ_API_KEY=...  && python live.py --city Delhi   # live

AQI (`build` downloads a 1.2 GB hourly file):

    python aqi.py build
    python aqi.py forecast --city Delhi --allow-stale
    python aqi.py check       # against official CPCB AQI
    python aqi.py report      # saved test results

Retrain: `python train.py` (PM2.5), or `python weather.py && python train.py --weather`.
`python aqi.py evaluate` skips folds that have a report; delete `reports/aqi_20*.json` to rerun all
(about 20 minutes on one core).

## Results
MAE is the average miss (lower is better). "Persistence" means "same as today". Onset means a new
episode: today is not Poor, but the forecast day is.

### PM2.5 (2026 test, all stations, no weather, µg/m³)
| Horizon | MAE model / persistence | Warning recall / precision | Persistence | Onset recall (precision): warning / persistence warning / 7-day mean |
|---|---|---|---|---|
| day+1 | 9.4 / 10.1 | 0.75 / 0.71 | 0.74 / 0.69 | 21% (47%) / 8% (37%) / 27% (30%) |
| day+2 | 11.8 / 13.3 | 0.67 / 0.65 | 0.67 / 0.58 | 25% (48%) / 11% (31%) / 28% (40%) |
| day+3 | 12.8 / 14.9 | 0.63 / 0.64 | 0.61 / 0.57 | 23% (51%) / 5% (31%) / 26% (42%) |

### Weather in 21 large cities (identical rows)
| Horizon | MAE without / with, 2025 | Onset recall, 2025 | MAE without / with, 2026 | Onset recall, 2026 |
|---|---|---|---|---|
| day+1 | 12.19 / 11.67 | 12% / 17% | 11.76 / 10.92 | 16% / 24% |
| day+2 | 15.90 / 14.54 | 17% / 26% | 15.12 / 14.15 | 25% / 32% |
| day+3 | 17.24 / 15.58 | 14% / 30% | 16.49 / 15.65 | 22% / 37% |

Weather was adopted on the 2025 columns. The test used weather forecasts made closer to each date than
live ones, so the live gain is probably smaller. Each run also saves the no-weather forecast
(`pm25_base`) to measure this.

### AQI (offline)
The multi-pollutant AQI model also beats persistence in every test. Full table below.

<details>
<summary>AQI tables, model choice and warning rules</summary>

2025 and 2026 (MAE in AQI points):

| Year | Day | MAE: LightGBM / ridge / persistence | F1: LightGBM / persistence | Recall / precision | Onset recall / precision | 80% range coverage: all days (Poor days) |
|---|---|---|---|---|---|---|
| 2025 | +1 | 19.5 / 19.9 / 20.8 | 0.77 / 0.75 | 0.76 / 0.77 | 15% / 51% | 81% (73%) |
| 2025 | +2 | 24.7 / 25.0 / 27.8 | 0.70 / 0.67 | 0.71 / 0.69 | 22% / 49% | 81% (70%) |
| 2025 | +3 | 26.8 / 27.0 / 30.9 | 0.67 / 0.63 | 0.71 / 0.64 | 28% / 45% | 81% (69%) |
| 2026 | +1 | 19.9 / 20.4 / 21.3 | 0.72 / 0.71 | 0.73 / 0.72 | 19% / 48% | 80% (68%) |
| 2026 | +2 | 25.1 / 25.6 / 28.2 | 0.65 / 0.62 | 0.68 / 0.63 | 26% / 44% | 80% (64%) |
| 2026 | +3 | 27.2 / 27.7 / 31.4 | 0.63 / 0.59 | 0.63 / 0.63 | 25% / 47% | 80% (63%) |

- 2025 was used to choose the model. 2026 had been looked at before, so it is not a clean test.
- Ridge regression is almost as good as LightGBM. The features give most of the value.
- The 80% range is less reliable on Poor days.

Walk-forward, 2023 and 2024:

| Year | Day | MAE: LightGBM / ridge / persistence | F1: LightGBM / persistence | Recall / precision | Onset recall / precision | 80% range coverage: all days (Poor days) |
|---|---|---|---|---|---|---|
| 2023 | +1 | 23.1 / 24.0 / 24.3 | 0.79 / 0.78 | 0.82 / 0.76 | 24% / 47% | 81% (78%) |
| 2023 | +2 | 29.8 / 30.6 / 32.6 | 0.73 / 0.71 | 0.78 / 0.69 | 32% / 46% | 81% (76%) |
| 2023 | +3 | 32.6 / 33.4 / 36.7 | 0.71 / 0.67 | 0.76 / 0.66 | 35% / 44% | 81% (76%) |
| 2024 | +1 | 21.7 / 22.1 / 23.0 | 0.76 / 0.74 | 0.78 / 0.73 | 21% / 45% | 80% (72%) |
| 2024 | +2 | 27.4 / 27.5 / 30.3 | 0.69 / 0.67 | 0.72 / 0.66 | 24% / 46% | 81% (72%) |
| 2024 | +3 | 29.6 / 29.8 / 33.5 | 0.67 / 0.64 | 0.71 / 0.63 | 27% / 43% | 82% (72%) |

On 2025, average F1 was LightGBM 0.7141, classifier 0.7138, ridge 0.7128, pollutant-max 0.7116.
There is no clear difference between them (no significance test was run). `forecast` is pinned to
LightGBM on AQI.

Feature importance (gain share, days +1 to +3, 2026-test AQI models): distance of today from its
14-day mean is first (37 to 51%), then season (22 to 24%). Gain share does not show cause.

AQI output columns: `category` is the band of the forecast value. `early_warning` uses a threshold
tuned for F1, below 200, so it can be True when `category` is not Poor. `watch` is a lower level;
about 1 in 3 watch-only days becomes Poor. `likely_driver` comes from the per-pollutant models.

Watch rule, 2025 (onset recall / precision):

| Day | Warning only | plus 7-day mean over 200 | plus lower model threshold |
|---|---|---|---|
| +1 | 15% / 51% | 29% / 32% | 33% / 39% |
| +2 | 22% / 49% | 30% / 39% | 31% / 43% |
| +3 | 28% / 45% | 33% / 41% | 34% / 42% |

Same comparison, 2026 (slightly less recall, better precision):

| Day | Warning plus 7-day mean rule | Warning plus model threshold rule |
|---|---|---|
| +1 | 33% / 32% | 32% / 38% |
| +2 | 35% / 38% | 33% / 41% |
| +3 | 32% / 40% | 31% / 43% |

</details>

## Daily automation
`.github/workflows/forecast.yml` tests, forecasts, builds the page and deploys it. Repository secrets:

- `OPENAQ_API_KEY`: required.
- `DATA_GOV_API_KEY`: optional, for the "AQI now" table.

If data is more than 2 days old, or more than 10% of stations fail, nothing is published and the old
page stays. If only the weather call fails, the no-weather model is used.
`weather.yml` is a manual experiment that compares models with and without weather.

## Forecast log
Every forecast is kept on the `forecast-log` branch (first run of each day). When CPCB publishes the
real values, score them:

    git clone -b forecast-log https://github.com/404rush/aqi-forecast ../forecast-log
    python score.py ../forecast-log/log

Logging started on 31 December 2026. Nothing can be scored yet, because the CPCB file ends earlier.

## Files
| File | Job |
|---|---|
| `core.py` | Shared loading, cleaning and features |
| `train.py`, `live.py` | PM2.5 training and daily forecast |
| `aqi.py` | AQI build, test and forecast |
| `weather.py`, `compare_weather.py` | Weather download and comparison |
| `now.py`, `site.py` | Current AQI and the web page |
| `score.py`, `log_forecast.sh` | Forecast log and scoring |
| `models/`, `reports/` | Saved models and test results |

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

Weather comes from [Open-Meteo](https://open-meteo.com/), recent pollution from
[OpenAQ](https://openaq.org/) and the current AQI from data.gov.in.

## Limits
- Most new Poor episodes are missed.
- All tests use CPCB data, but the live forecast uses OpenAQ. Live accuracy is not yet measured.
- The first live runs had data 2 days old, so one of the three forecast dates had already passed.
- The models learn only from targets before 2025 and are not refitted on newer data.
- No live AQI forecast. It needs hourly values of seven pollutants with checked units.
- Satellite aerosol, fires and static map layers are not used.

## License
Code: MIT (`LICENSE`). CPCB data, and data files derived from it in `reports/`: ODbL-1.0
(`LICENSE-DATA.md`).