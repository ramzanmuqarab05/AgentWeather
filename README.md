# AgentWeather

AgentWeather predicts the weather and air quality in Karachi for the next 24 hours.
It runs by itself in the cloud: it collects new data, makes forecasts, writes alerts and weather
reports, and retrains its models when needed.

Dashboard: https://agentweather-khi.streamlit.app
Report: [REPORT.md](REPORT.md)

Made by Muhammad Ramzan for the 10Pearls Shine data science internship.
[ramzanmuqarab05@gmail.com](mailto:ramzanmuqarab05@gmail.com) | [LinkedIn](https://www.linkedin.com/in/muhammad-ramzan-b16860369) | [Instagram](https://www.instagram.com/btw.mrkhan) | [GitHub](https://github.com/ramzanmuqarab05)

## What it predicts

- Air Quality Index (AQI)
- Temperature (°C)
- Rain (amount in mm and chance of rain)
- Humidity (%)
- UV index
- Wind speed and direction

## How it works

```
Weather APIs  ──►  Feature pipeline  ──►  Hopsworks (data + models)  ◄──  Training pipeline
(3 sources)        (hourly)                       │                       (daily, or on drift)
                                                  ▼
              Forecast Agent → Alert Agent → Report Agent → Drift Agent
                                                  │
                                                  ▼
                                        Streamlit dashboard
```

1. Collect data. GitHub Actions gets new data from Open-Meteo, OpenWeather and AQICN. A small
   timer job starts this about once an hour, because GitHub often skips normal scheduled jobs.
2. Prepare it. The pipeline joins the sources, fills missing values and creates features.
3. Store it. Data, models, forecasts and logs are saved in Hopsworks.
4. Train. Every day, five types of model are trained and compared. A new model is used only if it
   beats the current one.
5. Run the agents. Four LangGraph agents work one after another:
   - Forecast Agent predicts the next 24 hours.
   - Alert Agent checks for dangerous conditions and writes a warning.
   - Weather Report Agent writes a short news-style report.
   - Drift Agent checks whether the data or the model errors have changed, and asks for retraining.
6. Show the results. The dashboard reads everything from Hopsworks.

## Tools used

| Purpose | Tool |
|---|---|
| Language | Python 3.11 |
| Data and model storage | Hopsworks |
| Models | scikit-learn, PyTorch, statsmodels |
| Agents | LangGraph |
| AI text | Groq (`gpt-oss-120b`, with `gpt-oss-20b` as backup) |
| Explaining models | SHAP |
| Automation | GitHub Actions |
| Dashboard | Streamlit and Plotly |

## Project files

| File or folder | What it does |
|---|---|
| `agentweather/sources.py` | Gets data from the weather APIs |
| `agentweather/features.py` | Joins the sources, fills gaps and creates features |
| `agentweather/feature_pipeline.py` | Runs the hourly update or loads past data |
| `agentweather/models.py` | Contains the five types of model |
| `agentweather/training_pipeline.py` | Trains, compares and saves models |
| `agentweather/agents/graph.py` | Contains the four agents |
| `agentweather/llm.py` | Calls the AI model and handles failures |
| `agentweather/alerts.py` | Contains the alert rules |
| `agentweather/drift.py` | Checks for drift |
| `agentweather/store.py` | Reads from and writes to Hopsworks |
| `dashboard/app.py` | The dashboard |
| `scripts/` | Creates the data charts and the performance tables |
| `tests/` | Automated tests |
| `.github/workflows/` | The scheduled jobs |

## Set it up

### 1. Get the free keys

- [Hopsworks](https://run.hopsworks.ai): a project and an API key
- [OpenWeather](https://openweathermap.org/api): an API key
- [AQICN](https://aqicn.org/data-platform/token/): a token
- [Groq](https://console.groq.com): an API key

Open-Meteo does not need a key.

### 2. Add them to GitHub

In the repository, open Settings → Secrets and variables → Actions and add these secrets:

`HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `OPENWEATHER_API_KEY`, `AQICN_TOKEN`, `GROQ_API_KEY`

Optional: add `TEAM_WEBHOOK_URL` to get drift messages in Slack or Discord. To use another city, add
the variables `CITY_NAME`, `CITY_LAT`, `CITY_LON`, `CITY_TZ` and `AQICN_STATION`. If your Hopsworks
project is not on `eu-west.cloud.hopsworks.ai`, add the variable `HOPSWORKS_HOST`.

### 3. Load the past data

Open Actions → Historical backfill → Run workflow. This loads one year of data, trains the first
models and runs the agents. After that, the scheduled jobs run on their own.

### 4. Publish the dashboard

On [Streamlit Community Cloud](https://share.streamlit.io), create an app from this repository:

- Main file: `dashboard/app.py`
- Python version: 3.11
- Secrets: `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT` and `HOPSWORKS_HOST`

## Run it on your computer

Set `STORE_BACKEND=local` in a `.env` file (copy `.env.example`). Data is then saved in a local folder
instead of Hopsworks. On Windows this is required for the pipelines, because the Hopsworks client can
only save data from Linux or a newer Mac.

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\activate` on Windows, or `source .venv/bin/activate` on Linux and Mac.

```bash
pip install -r requirements.txt -r dashboard/requirements.txt
```
```bash
python -m agentweather.feature_pipeline --mode backfill --days 365
```
```bash
python -m agentweather.training_pipeline --reason manual
```
```bash
python -m agentweather.run_agents --force-report
```
```bash
streamlit run dashboard/app.py
```

To run the tests:

```bash
pytest -q
```
