"""Central configuration. Everything is overridable through environment variables (.env locally,
GitHub Actions secrets/vars in CI, Streamlit secrets on the dashboard host)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:  # optional locally, absent on some hosts
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str | None = None) -> str | None:
    val = os.getenv(name)
    return val if val not in (None, "") else default


@dataclass(frozen=True)
class City:
    name: str = _env("CITY_NAME", "Karachi")
    lat: float = float(_env("CITY_LAT", "24.8607"))
    lon: float = float(_env("CITY_LON", "67.0011"))
    timezone: str = _env("CITY_TZ", "Asia/Karachi")
    # AQICN feed: a city slug ("karachi"), "@<station id>", "A<id>" for community stations, or "geo" for the nearest one
    aqicn_station: str | None = _env("AQICN_STATION", "A401143")  # University of Karachi


@dataclass(frozen=True)
class Keys:
    openweather: str | None = _env("OPENWEATHER_API_KEY")
    aqicn: str | None = _env("AQICN_TOKEN")
    groq: str | None = _env("GROQ_API_KEY")
    hopsworks: str | None = _env("HOPSWORKS_API_KEY")
    hopsworks_project: str | None = _env("HOPSWORKS_PROJECT")
    hopsworks_host: str = _env("HOPSWORKS_HOST", "eu-west.cloud.hopsworks.ai")
    github_token: str | None = _env("GITHUB_TOKEN")
    github_repo: str | None = _env("GITHUB_REPOSITORY")
    team_webhook: str | None = _env("TEAM_WEBHOOK_URL")


CITY = City()
KEYS = Keys()

# Storage backend: "hopsworks" when an API key is present, otherwise a local parquet store
# (useful for development and tests). Force with STORE_BACKEND=local|hopsworks.
STORE_BACKEND = _env("STORE_BACKEND", "hopsworks" if KEYS.hopsworks else "local")
LOCAL_STORE_DIR = Path(_env("LOCAL_STORE_DIR", str(ROOT / "data" / "local_store")))

# ---- LLM -------------------------------------------------------------------------------------
LLM_BASE_URL = _env("LLM_BASE_URL", "https://api.groq.com/openai/v1")
# Ordered fallback chain of models; after the last one fails we use deterministic templates.
LLM_MODELS = [m.strip() for m in _env("LLM_MODELS", "openai/gpt-oss-120b,openai/gpt-oss-20b").split(",") if m.strip()]
LLM_TIMEOUT_S = float(_env("LLM_TIMEOUT_S", "30"))
LLM_RETRIES = int(_env("LLM_RETRIES", "2"))

# ---- Forecasting problem ---------------------------------------------------------------------
HORIZON = 24  # hours ahead; targets are observations shifted 24h into the future

# Observation columns (one fused value per hourly timestamp)
OBS_COLS = [
    "aqi", "pm2_5", "pm10", "temperature", "humidity", "precipitation", "rain",
    "uv_index", "wind_speed", "wind_dir_sin", "wind_dir_cos", "pressure", "cloud_cover",
]

# Model targets. rain = 1 if precipitation >= 0.1 mm in that hour -> its forecast is a probability.
# Wind direction is modelled as sin/cos components and reassembled into degrees.
TARGETS = [
    "aqi", "temperature", "precipitation", "rain", "humidity",
    "uv_index", "wind_speed", "wind_dir_sin", "wind_dir_cos",
]

# The six user-facing metrics and how they map onto targets
PUBLIC_METRICS = {
    "aqi": {"label": "AQI (US EPA)", "unit": "", "targets": ["aqi"]},
    "temperature": {"label": "Temperature", "unit": "°C", "targets": ["temperature"]},
    "precipitation": {"label": "Precipitation", "unit": "mm / rain prob.", "targets": ["precipitation", "rain"]},
    "humidity": {"label": "Humidity", "unit": "%", "targets": ["humidity"]},
    "uv_index": {"label": "UV Index", "unit": "", "targets": ["uv_index"]},
    "wind": {"label": "Wind", "unit": "m/s, °", "targets": ["wind_speed", "wind_dir_sin", "wind_dir_cos"]},
}

# Clip ranges applied to predictions
TARGET_BOUNDS = {
    "aqi": (0, 500), "temperature": (-30, 60), "precipitation": (0, 200), "rain": (0, 1),
    "humidity": (0, 100), "uv_index": (0, 16), "wind_speed": (0, 60),
    "wind_dir_sin": (-1, 1), "wind_dir_cos": (-1, 1),
}

# ---- Training --------------------------------------------------------------------------------
VAL_FRACTION = float(_env("VAL_FRACTION", "0.2"))
LSTM_SEQ_LEN = 24
LSTM_EPOCHS = int(_env("LSTM_EPOCHS", "25"))
SARIMAX_TRAIN_DAYS = int(_env("SARIMAX_TRAIN_DAYS", "45"))
MODEL_NAME = "agentweather_forecaster"

# ---- Drift ------------------------------------------------------------------------------------
DATA_DRIFT_PSI_THRESHOLD = float(_env("DATA_DRIFT_PSI_THRESHOLD", "0.25"))
MODEL_DRIFT_RATIO_THRESHOLD = float(_env("MODEL_DRIFT_RATIO_THRESHOLD", "1.5"))
DRIFT_WINDOW_HOURS = int(_env("DRIFT_WINDOW_HOURS", "168"))
MODEL_DRIFT_WINDOW_HOURS = int(_env("MODEL_DRIFT_WINDOW_HOURS", "72"))
RETRAIN_COOLDOWN_HOURS = int(_env("RETRAIN_COOLDOWN_HOURS", "12"))
TRAIN_WORKFLOW_FILE = _env("TRAIN_WORKFLOW_FILE", "training_pipeline.yml")

# ---- Feature store group names ---------------------------------------------------------------
FG = {
    "raw": "weather_raw_observations",
    "features": "weather_features",
    "ledger": "forecast_ledger",
    "ledger_runs": "forecast_ledger_runs",
    "alerts": "agent_alerts",
    "reports": "weather_reports",
    "calls": "agent_call_log",
    "failures": "agent_failure_log",
    "drift": "drift_log",
    "model_metrics": "model_metrics",
    "shap": "shap_importance",
    "shap_samples": "shap_samples",
}
