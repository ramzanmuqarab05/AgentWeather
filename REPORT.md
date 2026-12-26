# AgentWeather — Project Report

City: **Karachi** (24.86 N, 67.00 E; configurable). Horizon: **24 hours**, hourly resolution.
Metrics: AQI, temperature, precipitation (mm + rain probability), humidity, UV index, wind (speed + direction).

> **Where the numbers come from.** The results below come from a full local run on 19 Dec 2026:
> a 400-day backfill (9,613 hourly rows), training, the hourly pipeline and two agent-graph runs.
> That run used **Open-Meteo only**, because no OpenWeather, AQICN or Groq keys were configured.
> So the LLM agents ran on their template fallbacks, which this report also covers.
> Once the deployed system has run for a while, refresh the numbers with
> `python scripts/agent_performance.py > reports/agent_performance.md` and `python scripts/eda.py`.
> Full tables: [reports/agent_performance_local.md](reports/agent_performance_local.md),
> [reports/eda/summary.md](reports/eda/summary.md).

## 1. Data sources

| Source | Used for | History | Notes |
|---|---|---|---|
| Open-Meteo Archive (ERA5) | temperature, humidity, precipitation, wind, pressure, cloud | yes (backfill) | ~5-day lag, so recent days come from the forecast API's `past_days` |
| Open-Meteo Forecast API (`past_days=7`) | same weather variables, recent hours | 7–92 days | hourly runs re-pull 7 days, which heals short outages |
| Open-Meteo Air Quality (CAMS) | PM2.5, PM10, **UV index** | from 2022 | only free hourly UV source |
| OpenWeather Current Weather | weather at the current hour | live only | weather fallback |
| OpenWeather Air Pollution (current + history) | PM2.5, PM10 | from late 2020, free | averaged with Open-Meteo PM |
| AQICN feed | station AQI | live only | last-resort AQI when no concentration source exists |

**Fusion: one record per UTC hour** (`agentweather/features.py`)
- *Weather: source priority, Open-Meteo first, OpenWeather second.* Open-Meteo is the only weather
  source with free hourly history. Preferring it keeps training (backfill) and serving (hourly) on the
  same source, which avoids train/serve skew. OpenWeather fills the hours Open-Meteo is missing, and its
  raw values are still stored in `weather_raw_observations` for comparison.
- *Particulates: average.* PM2.5 and PM10 are averaged over every source that reports concentrations
  for the hour. AQI is then **recomputed with the US EPA formula** (2024 PM2.5 breakpoints, max of the
  PM2.5 and PM10 sub-indices). That gives one AQI definition across sources: OpenWeather's own index is
  a 1–5 scale, Open-Meteo's `us_aqi` uses 24 h averages, and AQICN reports station sub-indices.
- *Rain probability:* the target `rain` = 1 if precipitation ≥ 0.1 mm in that hour, so the model's
  output for it, clipped to [0, 1], is a probability.
- *Wind direction* is modelled as sin/cos components and reassembled with `atan2`, which avoids the
  break between 359° and 0°.

## 2. Imputation

The strategy is documented and tested in `features.impute` and `test_imputation_short_and_long_gaps`:

1. Re-index to a complete hourly grid. A missing hourly run becomes an explicit NaN row.
2. Gaps of **≤ 3 h**: time-linear interpolation. Wind sin/cos are interpolated, then re-normalised.
3. **Longer gaps**: seasonal-naive fill with the value 24 h earlier, then 24 h later, repeated up to 7
   days. This keeps the daily cycle through multi-hour API outages, where interpolation would flatten
   it (for example, it would draw a straight line through a UV peak).
4. Series edges: forward/back fill, then the column median.
5. Every imputed cell is flagged in `imp_<metric>`. The share is reported by the pipeline, shown on
   the dashboard (EDA tab), and is 0.0–0.1 % on the backfill.

Source fallback (priority fusion) is the first line of imputation. The hourly job also re-fetches
the last 7 days each run, so an outage is overwritten by real data once the API recovers.

## 3. Features and targets

- Time: hour, day, day of week, month, day of year, weekend flag, and cyclic hour/day-of-year encodings.
- Derived, for AQI, PM2.5, temperature, humidity, precipitation, UV, wind speed and pressure:
  1 h and 3 h rate of change, 6 h and 24 h rolling mean, 24 h rolling std, and the 24 h lag.
  Also 24 h rain total and rainy-hour count. 73 model features in total.
- Targets: `target_<m>(t) = obs_m(t + 24h)`, created by the same code in backfill and hourly mode.
  The newest 24 rows have no target and are used only for forecasting. Predicting from each of them
  gives the 24 hourly forecasts for t+1 … t+24.

## 4. Models

Each of the 9 targets gets five forecasters behind one interface (`agentweather/models.py`):

| Family | Model | Notes |
|---|---|---|
| Baseline | **Naive**: the value 24 h before the target time | every model is compared against it |
| Statistical | **SARIMAX(2,0,0)×(1,0,0,24)** with daily Fourier exogenous terms, 45-day window | 24-step forecasts computed in closed form from the Kalman-filtered state, so every validation hour is scored, not a subsample |
| Classical ML | **Ridge** (standardised) and **Random Forest** (150 trees, depth 14) | |
| Deep learning | **LSTM** (PyTorch, 24-step window, 48 units, early stopping) | learns the residual over persistence |

**Validation:** time-based split with the newest 20 % as validation (1,917 h), plus a **24 h purge gap**
so that no training target falls inside the validation period. Scores: RMSE, MAE and R² per metric.
For wind direction the error is the circular angle error in degrees.

**Validation RMSE (local run, lower is better):**

| target | naive | Ridge | RF | LSTM | SARIMAX | selected | skill vs naive |
|---|---|---|---|---|---|---|---|
| AQI | 24.75 | **22.89** | 23.59 | 25.64 | 27.03 | Ridge | 7.5 % |
| temperature °C | 1.243 | 1.296 | 1.279 | **1.222** | 1.943 | LSTM | 1.7 % |
| precipitation mm | 0.053 | **0.039** | 0.045 | 0.041 | 0.046 | Ridge | 27 % |
| rain probability | 0.158 | **0.116** | 0.124 | 0.129 | 0.219 | Ridge | 27 % |
| humidity % | 15.67 | 14.86 | **13.94** | 14.05 | 19.87 | RF | 11 % |
| UV index | 0.285 | 0.296 | 0.279 | **0.271** | 0.518 | LSTM | 4.9 % |
| wind speed m/s | 0.853 | **0.706** | 0.719 | 0.825 | 1.065 | Ridge | 17 % |
| wind direction ° | 48.9 | **45.1** | 48.0 | 49.4 | 79.5 | Ridge | 7.6 % |

What this shows:
- Every metric's selected model beats the 24 h persistence baseline. The gain is small for
  temperature and UV (R² ≈ 0.91 and 0.98 already for naive: tomorrow at this hour looks like today)
  and largest for precipitation, rain and wind.
- SARIMAX is the weakest family. A univariate model with one seasonal AR term cannot use the
  cross-variable signal (pressure, humidity, PM history) that the ML models use.
- R² for precipitation and rain is near zero or negative for every model. Rain falls in only 5.8 %
  of hours, and on hour-level timing a constant forecast is hard to beat. RMSE still improves 27 %.

**Registry policy (champion/challenger).** The registered champion is reloaded and re-scored on the
**same new validation window**, target by target. A target's model is replaced only when the
challenger's RMSE is strictly lower, and a new bundle version is registered only if at least one
target improved. This is tested in `test_end_to_end_local`: a naive-only run cannot replace Ridge.

**Explainability.** SHAP TreeExplainer on the Random Forest for every target. Mean |SHAP| and
sample-level values are stored in the Feature Store and shown as an importance bar chart and a
beeswarm. For AQI the top features are the current AQI and PM2.5, the seasonal position
(`doy_cos`, `day_of_year`), then 24 h mean pressure and pressure. That matches the EDA: AQI
correlates with pressure (+0.42) and with wind speed (−0.37), as stagnant winter high-pressure air
traps pollution. Temperature is driven by its own current, lagged and rolling values. Rain depends on
24 h temperature variability, wind speed and recent UV (a cloud proxy).

## 5. Agentic layer (LangGraph)

```
load_context → forecast_agent → alert_agent ─(daily | new alert | forced)→ report_agent → drift_agent → persist
                                            └────────────── otherwise ───────────────→ drift_agent
```

- **Shared state:** each run loads the previous row of `forecast_ledger_runs` (active alert IDs, last
  report time, last retrain trigger, model version) and writes a new one. That is how the Report Agent
  knows a report is due and the Drift Agent enforces its retrain cooldown.
- **Forecast Agent:** loads the latest features and the champion bundle and predicts the next 24 hours
  for every target. It writes 240 rows per run to the **Forecast Ledger** (time, metric, forecast, model
  family, version, horizon). If one model fails, persistence is used for that target and the error is
  recorded.
- **Alert Agent:** **fixed rules decide whether there is an alert** (20 rules over all six metrics: EPA
  AQI bands, heat and cold, hourly rain intensity, rain probability ≥ 70 %, humidity extremes, WHO UV
  bands, Beaufort wind). The LLM only words the alert for the general public, sensitive groups and
  outdoor workers. The model never decides that a hazard exists, so a hallucination cannot create or
  suppress an alert.
- **Weather Report Agent:** a news-style headline and three paragraphs written from the forecast
  summary and the alerts. It runs daily, after a new alert, or when forced.
- **Drift Agent:** see §6. Detected drift is logged, notifies the team (webhook if configured, the drift
  log otherwise), and dispatches the training workflow via the GitHub API with a 12 h cooldown.
- **Fallbacks:** primary Groq model (2 retries with backoff) → second model → deterministic template.
  Output is validated: JSON must parse, contain all keys, and have non-trivial text. Invalid output
  counts as a failure and moves on to the next model.

## 6. Drift detection

- **Data drift:** PSI between the live 7-day window and the training distribution for 8 monitored
  features.
- **Model drift:** live RMSE over the last 72 h divided by the champion's validation RMSE, per target.
  The live error uses the earliest-issued ledger forecast for each hour, so it is a true 24 h-ahead
  error. Threshold: 1.5, with at least 12 matched hours.
- Every check (score, threshold, detected, action) is written to `drift_log`. The dashboard shows
  events, PSI and RMSE-ratio trends, and forecast-vs-actual.

## 7. Issues found and fixes

| Issue | Fix |
|---|---|
| The Open-Meteo air-quality range call returned **future forecast hours** for today, which leaked into "observations" | clip every source to `≤ now` |
| Data drift fired on 7 of 8 features in the first run: one winter week was being compared against a full year, so seasonality looked like drift | **seasonal reference**: training rows within ±30 days of the live window's day of year |
| PSI over one autocorrelated week is noisy even against the same season (ordinary historical weeks scored 0.3–7) | **per-feature thresholds calibrated** as the 95th percentile of historical weekly PSI, with 0.25 as a floor. Recent weeks now show 0 events; early-autumn weeks with no same-season history still flag |
| LSTM underfit (temperature RMSE 2.13 vs naive 1.24) | predict the residual over persistence, lower learning rate, more patience → 1.22, best on temperature and UV |
| SARIMAX reverted to a 90-day mean daily profile (temperature RMSE 3.15) | add a seasonal AR(24) term, shorten the window to 45 days → 1.94 |
| SARIMAX transition matrix was 2-D for time-invariant models, so closed-form forecasting crashed | handle both 2-D and 3-D system matrices |
| SQL keywords (`timestamp`, `rank`, `sample`) as feature names can break offline-store queries | the Hopsworks adapter maps them to `event_ts`, `feature_rank`, `sample_idx` on write and back on read |
| Intel macOS has no recent PyTorch/numba wheels | documented local pins; CI and production run on Linux |
| Groq shut down `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` on 16 Aug 2026, so every LLM call would have failed | switched to `openai/gpt-oss-120b` with `openai/gpt-oss-20b` as fallback, low reasoning effort and a larger token limit |
| A failed retrain dispatch still started the 12 h cooldown, and a network error there would have ended the run before its logs were saved | failures are caught and logged as `retrain_dispatch_failed_*`, and the cooldown starts only after a successful request (tested) |
| `hopsworks` 5.3 was newer than the 5.2 server, and its Delta writer (`hops-deltalake`) has no Windows build | client pinned to `5.2.*`; feature-store writes run on Linux (GitHub Actions), Windows development uses the local store |
| AQICN's nearest-station lookup for Karachi returned a station in **Delhi**, and the US Consulate station has been offline since March 2025 | use the live University of Karachi station (`A401143`); readings from over 50 km away or over 24 h old are rejected (tested) |
| The first agent run on GitHub Actions failed when Hopsworks storage returned a read error while saving the weather report | feature-store reads and writes retry storage and network faults with a growing delay; writes upsert on the primary key, so a retry cannot duplicate rows (tested) |
| OpenWeather's air-pollution history timed out for older dates, adding about 40 minutes to the backfill and returning nothing | history is read newest first in 3-day chunks and stops after two failures; Open-Meteo supplies the full year |
| The Hopsworks client connected to the default host, but the project lives on the `eu-west` instance | configurable `HOPSWORKS_HOST` in the code and workflows |

## 8. Agent performance

From the local run, a single day; refresh after deployment with `scripts/agent_performance.py`.

- **Forecast Agent:** 2 runs, 240 forecasts each, 0 errors.
- **Alert quality:** 1 alert issued (AQI advisory, peak 142 AQI, "unhealthy for sensitive groups").
  The second run recognised it as already active, so no duplicate alert, report or LLM call.
  Precision and recall are computed automatically once alert windows have passed:
  - *Precision:* the share of finished alerts whose hazard was observed within ±3 h.
  - *Recall:* the share of observed hazard days, per rule, that had an alert covering them.

  Neither could be scored yet: the only alert window had not ended.
- **Drift detection:** 16 checks, 0 events. That is the correct result for a week that matches its
  season, and it compares with 7 false positives before the fixes in §7. Backtested over the validation
  weeks, flags appeared only in early autumn (no same-season training data) and not in the six most
  recent weeks.
- **LLM calls:** 2 calls (alert and report), both logged as `skipped_no_key` in the call and failure
  logs. Both agents produced their template output, which shows the fallback path working end to end.
  The retry, invalid-output and next-model paths are covered by `test_llm_invalid_json_moves_to_next_model`.
  With a Groq key, the dashboard's Agent Activity tab reports success rate, latency p50/p95 and every
  failed call.

## 9. Reproducing

See [README.md](README.md): set the secrets, run the *Historical backfill* workflow once, and
deploy `dashboard/app.py` on Streamlit Community Cloud. Run the tests with `pytest -q` (14 tests,
offline).
