# AgentWeather 🌤️

End-to-end, serverless forecasting of six weather and air-quality metrics for one city, 24 hours ahead,
with a LangGraph agent layer that forecasts, raises alerts, writes a news-style weather report and
watches for drift.

**Metrics:** AQI · temperature (°C) · precipitation (mm + rain probability) · humidity (%) · UV index · wind (speed + direction)

**Dashboard:** `<add your Streamlit Community Cloud URL here>` · **Report:** [REPORT.md](REPORT.md)

```
              every hour (GitHub Actions)                         daily + on drift (GitHub Actions)
 OpenWeather ─┐                                                ┌──────────────────────────────────┐
 AQICN ───────┼─► feature_pipeline ──► Hopsworks Feature Store ─► training_pipeline                │
 Open-Meteo ──┘   fuse · impute ·      weather_raw_observations │  naive · Ridge · RF · LSTM ·      │
                  features · targets   weather_features         │  SARIMAX → champion/challenger    │
                         │                                      └──────────► Model Registry ◄──────┘
                         ▼                                                        │
   LangGraph:  load_context → Forecast Agent → Alert Agent ─?→ Report Agent → Drift Agent → persist
                              (ledger)        (rules + LLM)    (LLM)          (PSI, RMSE ratio,
                                                                               dispatch retrain)
                         │
                         ▼
          Forecast Ledger · alerts · reports · call log · failure log · drift log  (all Feature Store)
                         │
                         ▼
                 Streamlit dashboard (forecast, report, agent activity, SHAP, EDA, drift)
```

## Repository layout

| Path | What it does |
|---|---|
| `agentweather/sources.py` | API clients: OpenWeather (weather + air pollution), AQICN, Open-Meteo (weather + air quality) |
| `agentweather/features.py` | Source fusion, imputation, time & derived features, 24h-shifted targets |
| `agentweather/feature_pipeline.py` | `--mode hourly` and `--mode backfill` — same code path for both |
| `agentweather/models.py` | Naive, Ridge, Random Forest, LSTM (PyTorch), SARIMAX forecasters with one interface |
| `agentweather/training_pipeline.py` | Time split, evaluation (RMSE/MAE/R²), champion/challenger, registry, SHAP |
| `agentweather/agents/graph.py` | LangGraph graph: Forecast, Alert, Weather Report and Drift agents |
| `agentweather/llm.py` | Groq (OpenAI-compatible) client: retries → second model → template fallback, all calls logged |
| `agentweather/alerts.py` | Fixed hazard rules for all six metrics, template messages, alert-quality evaluation |
| `agentweather/drift.py` | PSI data drift (seasonal reference, calibrated thresholds), model-drift error join |
| `agentweather/store.py` | Hopsworks Feature Store + Model Registry; identical local parquet store for dev/tests |
| `dashboard/app.py` | Streamlit dashboard (its own light `requirements.txt`, no torch) |
| `scripts/eda.py` | EDA figures + summary per metric → `reports/eda/` |
| `scripts/agent_performance.py` | Model, alert, drift and LLM-failure statistics for the report |
| `.github/workflows/` | `feature_pipeline.yml` (hourly + agents), `training_pipeline.yml` (daily + dispatch), `backfill.yml`, `ci.yml` |

## Setup

1. **Accounts and keys** (all free): [Hopsworks](https://run.hopsworks.ai) API key and project (set `HOPSWORKS_HOST` if your instance is not `eu-west.cloud.hopsworks.ai`),
   [OpenWeather](https://openweathermap.org/api) key, [AQICN](https://aqicn.org/data-platform/token/) token,
   [Groq](https://console.groq.com) key. Open-Meteo needs no key.
2. **GitHub repository secrets:** `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `OPENWEATHER_API_KEY`,
   `AQICN_TOKEN`, `GROQ_API_KEY`, optionally `TEAM_WEBHOOK_URL` (Slack/Discord webhook for drift notices).
   **Repository variables** (optional, default Karachi): `CITY_NAME`, `CITY_LAT`, `CITY_LON`, `CITY_TZ`, `AQICN_STATION`.
3. **Backfill once:** Actions → *Historical backfill* → Run (365 days). It backfills features and targets,
   trains the first models and runs the agents once.
4. The hourly and daily schedules then run on their own. The Drift Agent dispatches *Training pipeline*
   with `reason=drift` (12h cooldown) through the `GITHUB_TOKEN` (`actions: write`).
5. **Dashboard:** on [Streamlit Community Cloud](https://share.streamlit.io) create an app from this repo with
   main file `dashboard/app.py`, and add `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `HOPSWORKS_HOST` and the `CITY_*` values under
   *Secrets* (TOML, e.g. `HOPSWORKS_API_KEY = "..."`).

### Run locally

Without `HOPSWORKS_API_KEY` everything uses a local parquet store in `data/local_store`, so the whole
system runs offline apart from the weather APIs.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
```
```bash
pip install -r requirements.txt
```
```bash
python -m agentweather.feature_pipeline --mode backfill --days 365
```
```bash
python -m agentweather.training_pipeline --reason manual
```
```bash
python -m agentweather.feature_pipeline --mode hourly && python -m agentweather.run_agents --force-report
```
```bash
streamlit run dashboard/app.py
```
```bash
pytest -q
```

On an Intel Mac, recent PyTorch has no wheels: install `torch==2.2.2 "numpy<2" "pyarrow<19"` first.
