"""Fusion, imputation, feature engineering and target creation.

Fusion strategy (one record per UTC hour)
- Weather (temperature, humidity, precipitation, wind, pressure, cloud): SOURCE PRIORITY
  Open-Meteo first, OpenWeather second. Open-Meteo is the only weather source with free hourly
  history, so preferring it keeps training (backfill) and serving (hourly) on the same source and
  avoids train/serve skew. OpenWeather fills hours Open-Meteo is missing.
- Particulates / AQI: AVERAGE of every source that reports concentrations for that hour
  (OpenWeather Air Pollution, Open-Meteo Air Quality); AQI is recomputed from the averaged PM2.5 /
  PM10 with the EPA formula. AQICN is used only when no concentration source exists for the hour
  (its values are station AQI sub-indices, not concentrations).
- UV index: Open-Meteo Air Quality (the only free hourly UV source).

Imputation strategy (documented in REPORT.md)
1. Re-index to a complete hourly grid.
2. Gaps of <= 3 hours: time-linear interpolation (wind direction is interpolated on its sin/cos
   components and re-normalised).
3. Longer gaps: seasonal-naive fill with the value 24h earlier (then 24h later), which keeps the
   diurnal cycle intact through multi-hour API outages.
4. Anything left (edges of the series): forward/back fill, then column median.
Every imputed cell is flagged in `imp_<column>` so the share of imputed data is visible.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HORIZON, OBS_COLS, TARGETS

WEATHER_COLS = ["temperature", "humidity", "precipitation", "wind_speed", "wind_dir_sin",
                "wind_dir_cos", "pressure", "cloud_cover"]
WEATHER_PRIORITY = ["open_meteo", "openweather"]
PM_SOURCES = ["openweather_air", "open_meteo_air"]
FLAG_COLS = ["aqi", "temperature", "humidity", "precipitation", "uv_index", "wind_speed"]
DERIVED_BASE = ["aqi", "pm2_5", "temperature", "humidity", "precipitation", "uv_index", "wind_speed", "pressure"]


# ----------------------------------------------------------------------------- fusion
def raw_long(sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack per-source frames into one table (timestamp, source, values...) for the raw FG."""
    frames = []
    for name, df in sources.items():
        if df is None or df.empty:
            continue
        f = df.copy()
        f.index = pd.DatetimeIndex(f.index).floor("h")
        f = f.groupby(level=0).mean(numeric_only=True)
        f["source"] = name
        frames.append(f.reset_index().rename(columns={"index": "timestamp"}))
    if not frames:
        return pd.DataFrame(columns=["timestamp", "source"])
    out = pd.concat(frames, ignore_index=True)
    for c in ["temperature", "humidity", "precipitation", "wind_speed", "wind_dir_sin", "wind_dir_cos",
              "pressure", "cloud_cover", "pm2_5", "pm10", "uv_index", "aqi", "ow_index"]:
        if c not in out:
            out[c] = np.nan
        out[c] = out[c].astype(float)
    return out


def fuse(raw: pd.DataFrame) -> pd.DataFrame:
    """raw long table -> one row per hour with OBS_COLS (unimputed)."""
    if raw.empty:
        return pd.DataFrame(columns=OBS_COLS)
    by_src = {s: g.set_index("timestamp").sort_index() for s, g in raw.groupby("source")}
    idx = pd.DatetimeIndex(sorted(raw["timestamp"].unique()), name="timestamp")
    obs = pd.DataFrame(index=idx)

    for col in WEATHER_COLS:
        val = pd.Series(np.nan, index=idx)
        for src in WEATHER_PRIORITY:
            if src in by_src and col in by_src[src]:
                val = val.fillna(by_src[src][col].reindex(idx))
        obs[col] = val

    for col in ["pm2_5", "pm10"]:
        parts = [by_src[s][col].reindex(idx) for s in PM_SOURCES if s in by_src and col in by_src[s]]
        obs[col] = pd.concat(parts, axis=1).mean(axis=1) if parts else np.nan

    from .aqi import us_aqi
    obs["aqi"] = us_aqi(obs["pm2_5"], obs["pm10"])
    if "aqicn" in by_src:
        obs["aqi"] = obs["aqi"].fillna(by_src["aqicn"]["aqi"].reindex(idx))

    obs["uv_index"] = by_src["open_meteo_air"]["uv_index"].reindex(idx) if "open_meteo_air" in by_src else np.nan
    obs["rain"] = np.where(obs["precipitation"].isna(), np.nan, (obs["precipitation"] >= 0.1).astype(float))
    return obs[OBS_COLS]


# ----------------------------------------------------------------------------- imputation
def impute(obs: pd.DataFrame, max_interp_gap: int = 3) -> pd.DataFrame:
    if obs.empty:
        return obs
    obs = obs.sort_index()
    grid = pd.date_range(obs.index.min(), obs.index.max(), freq="h", name="timestamp")
    df = obs.reindex(grid).astype(float)
    missing = df.isna()

    for col in df.columns:
        s = df[col]
        if s.isna().all():
            continue
        # 1) short gaps: interpolate only runs of <= max_interp_gap NaNs
        run_id = s.notna().cumsum()
        run_len = s.isna().groupby(run_id).transform("sum")
        interp = s.interpolate(method="time", limit_area="inside")
        s = s.where(~(s.isna() & (run_len <= max_interp_gap)), interp)
        # 2) seasonal-naive for longer gaps: value 24h before, then 24h after (repeat for multi-day gaps)
        for _ in range(7):
            if not s.isna().any():
                break
            s = s.fillna(s.shift(24)).fillna(s.shift(-24))
        # 3) edges
        s = s.ffill().bfill().fillna(s.median())
        df[col] = s

    # keep physical consistency
    norm = np.sqrt(df["wind_dir_sin"] ** 2 + df["wind_dir_cos"] ** 2).replace(0, 1)
    df["wind_dir_sin"] /= norm
    df["wind_dir_cos"] /= norm
    df["humidity"] = df["humidity"].clip(0, 100)
    df["precipitation"] = df["precipitation"].clip(lower=0)
    df["uv_index"] = df["uv_index"].clip(lower=0)
    df["rain"] = (df["precipitation"] >= 0.1).astype(float)

    for col in FLAG_COLS:
        df[f"imp_{col}"] = missing[col].astype(int)
    return df


# ----------------------------------------------------------------------------- features
def build_features(obs: pd.DataFrame) -> pd.DataFrame:
    """Imputed hourly observations -> feature table (timestamp index), targets included."""
    df = obs.copy().sort_index()
    t = df.index
    df["hour"] = t.hour
    df["day"] = t.day
    df["day_of_week"] = t.dayofweek
    df["month"] = t.month
    df["day_of_year"] = t.dayofyear
    df["is_weekend"] = (t.dayofweek >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * t.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * t.hour / 24)
    df["doy_sin"] = np.sin(2 * np.pi * t.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * t.dayofyear / 365.25)

    for c in DERIVED_BASE:
        s = df[c]
        df[f"{c}_chg_1h"] = s.diff(1)          # rate of change per hour
        df[f"{c}_chg_3h"] = s.diff(3) / 3      # smoothed rate of change per hour
        df[f"{c}_roll6"] = s.rolling(6, min_periods=1).mean()
        df[f"{c}_roll24"] = s.rolling(24, min_periods=1).mean()
        df[f"{c}_std24"] = s.rolling(24, min_periods=2).std()
        df[f"{c}_lag24"] = s.shift(24)
    df["precipitation_sum24"] = df["precipitation"].rolling(24, min_periods=1).sum()
    df["rain_hours24"] = df["rain"].rolling(24, min_periods=1).sum()

    # targets: observation HORIZON hours ahead (needs a contiguous hourly index)
    for m in TARGETS:
        df[f"target_{m}"] = df[m].shift(-HORIZON)

    # warm-up rows lack lags; fill with the current value so short histories still work
    for c in DERIVED_BASE:
        df[f"{c}_lag24"] = df[f"{c}_lag24"].fillna(df[c])
        df[f"{c}_chg_1h"] = df[f"{c}_chg_1h"].fillna(0)
        df[f"{c}_chg_3h"] = df[f"{c}_chg_3h"].fillna(0)
        df[f"{c}_std24"] = df[f"{c}_std24"].fillna(0)
    df.index.name = "timestamp"
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if not c.startswith("target_") and not c.startswith("imp_") and c != "timestamp"]


def target_col(m: str) -> str:
    return f"target_{m}"
