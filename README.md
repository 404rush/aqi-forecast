# Urban AQI forecasting (India, CPCB)

Two pipelines. `aqi.py` forecasts the multi-pollutant CPCB AQI (no lead data). `train.py` and
`live.py` forecast PM2.5 and are the only live path.

## AQI
    pip install -r requirements.txt
    python aqi.py build       # downloads a 1.2 GB hourly file
    python aqi.py check
    python aqi.py evaluate    # walk-forward folds, about 20 min on one core; resumable
    python aqi.py report
    python aqi.py forecast --city Delhi --allow-stale

AQI = worst sub-index of PM2.5, PM10, NO2, SO2, NH3 (24 h mean), CO and ozone (max 8 h mean),
with 16 hours of data and 3 pollutants including a PM. Days are IST calendar days.
Against CPCB's official 4 p.m. AQI (851,527 station-days): correlation 0.97, mean gap 14 points,
same category 81%, same Poor-or-worse call 96.5%.

Selection rule: best Poor-or-worse (AQI over 200) F1 on 2025. Chosen: LightGBM on AQI directly.
It beat per-pollutant-then-max and the classifier only marginally. Thresholds come from the year
before each test year. 2026 had been looked at before (PM2.5 work), so it is not a clean test.

| Test year | Horizon | MAE LightGBM / ridge / persistence | Alert recall / precision | Persistence recall / precision | Onset recall (precision): LightGBM / classifier / 7-day mean |
|---|---|---|---|---|---|
| 2023 | day+1 | 23.1 / 24.0 / 24.3 | 0.82 / 0.76 | 0.81 / 0.75 | 24% (47%) / 26% (47%) / 41% (30%) |
| 2023 | day+2 | 29.8 / 30.6 / 32.6 | 0.78 / 0.69 | 0.77 / 0.66 | 32% (46%) / 39% (42%) / 40% (38%) |
| 2023 | day+3 | 32.6 / 33.4 / 36.7 | 0.76 / 0.66 | 0.75 / 0.61 | 35% (44%) / 42% (40%) / 41% (38%) |
| 2024 | day+1 | 21.7 / 22.1 / 23.0 | 0.78 / 0.73 | 0.76 / 0.73 | 21% (45%) / 25% (44%) / 39% (29%) |
| 2024 | day+2 | 27.4 / 27.5 / 30.3 | 0.72 / 0.66 | 0.70 / 0.64 | 24% (46%) / 31% (42%) / 38% (36%) |
| 2024 | day+3 | 29.6 / 29.8 / 33.5 | 0.71 / 0.63 | 0.66 / 0.61 | 27% (43%) / 38% (39%) / 37% (37%) |
| 2025 | day+1 | 19.5 / 19.9 / 20.8 | 0.76 / 0.77 | 0.78 / 0.73 | 15% (51%) / 19% (48%) / 29% (28%) |
| 2025 | day+2 | 24.7 / 25.0 / 27.8 | 0.71 / 0.69 | 0.69 / 0.65 | 22% (49%) / 27% (44%) / 29% (36%) |
| 2025 | day+3 | 26.8 / 27.0 / 30.9 | 0.71 / 0.64 | 0.63 / 0.63 | 28% (45%) / 29% (44%) / 32% (38%) |
| 2026 | day+1 | 19.9 / 20.4 / 21.3 | 0.73 / 0.72 | 0.73 / 0.69 | 19% (48%) / 18% (51%) / 32% (28%) |
| 2026 | day+2 | 25.1 / 25.6 / 28.2 | 0.68 / 0.63 | 0.64 / 0.60 | 26% (44%) / 24% (48%) / 32% (36%) |
| 2026 | day+3 | 27.2 / 27.7 / 31.4 | 0.63 / 0.63 | 0.64 / 0.55 | 25% (47%) / 28% (46%) / 31% (37%) |

- LightGBM has lower MAE and higher F1 than persistence in all 12 year-horizons.
- Ridge is close behind. Most of the gain comes from the features, not the trees.
- Most new Poor episodes are still missed.
- Largest gain share (day+1, day+3): distance of today from its 14-day mean, then season
  (reports/importance_h*.csv). Gain share is not a causal measure.

## PM2.5
    python train.py
    python live.py --offline --city Delhi --allow-stale
    export OPENAQ_API_KEY=... ; python live.py --city Delhi
    python weather.py ; python train.py --weather ; python live.py --city Delhi --weather

2026 test, no weather. Alert threshold picked on 2025.

| Horizon | MAE model / persistence | Alert recall / precision | Persistence | Onset recall (precision): alert / persistence alert / 7-day mean |
|---|---|---|---|---|
| day+1 | 9.4 / 10.1 | 0.75 / 0.71 | 0.74 / 0.69 | 21% (47%) / 8% (37%) / 27% (30%) |
| day+2 | 11.8 / 13.3 | 0.67 / 0.65 | 0.67 / 0.58 | 25% (48%) / 11% (31%) / 28% (40%) |
| day+3 | 12.8 / 14.9 | 0.63 / 0.64 | 0.61 / 0.57 | 23% (51%) / 5% (31%) / 26% (42%) |

## Limits
- There is no live AQI path. It needs hourly OpenAQ data for seven pollutants with checked units.
- Data ends 16 December 2026. Offline output is a demo.
- weather.py and the OpenAQ calls were not run against the real APIs.
- CPCB and OpenAQ parity is untested; live city and state averages use only matched stations.
- Historical Forecast weather has a short lead time at all horizons.
- The PM2.5 pipeline uses CPCB's daily file; its completeness rule is unknown.

Data: CPCB via github.com/Vonter/india-cpcb-aqi (ODbL-1.0).
