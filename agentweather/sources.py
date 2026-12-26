"""Raw data clients. Every function returns a DataFrame indexed by an hourly, tz-naive UTC
timestamp with standardised column names, or an empty frame when the source is unavailable
(missing key, HTTP error). Callers never crash because one API is down: the gap is imputed later.

Sources
- OpenWeather current weather + Air Pollution (current and history, free tier)     [key required]
- AQICN city/station feed (current AQI and dominant pollutant)                     [token required]
- Open-Meteo weather (archive for backfill, forecast API with past_days for recent) [no key]
- Open-Meteo air quality (PM2.5, PM10, UV index; history from 2022)                [no key]
"""
from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from .aqi import us_aqi
from .config import CITY, KEYS

log = logging.getLogger(__name__)
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "agentweather/1.0"


def _get(url: str, params: dict, retries: int = 3, timeout: int = 30) -> dict | list | None:
    for attempt in range(retries):
        try:
            r = SESSION.get(url, params=params, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"{r.status_code}")
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # network, HTTP, JSON
            wait = 2 ** attempt
            log.warning("GET %s failed (%s), attempt %d/%d", url.split("?")[0], exc, attempt + 1, retries)
            if attempt < retries - 1:
                time.sleep(wait)
    return None



def _empty() -> pd.DataFrame:
    return pd.DataFrame(index=pd.DatetimeIndex([], name="timestamp"))


def _wind_components(deg):
    rad = np.deg2rad(np.asarray(deg, dtype=float))
    return np.sin(rad), np.cos(rad)


# ----------------------------------------------------------------------------- Open-Meteo
OM_WEATHER_VARS = "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m,pressure_msl,cloud_cover"
OM_AIR_VARS = "pm2_5,pm10,uv_index"


def _om_frame(payload: dict | None) -> pd.DataFrame:
    if not payload or "hourly" not in payload:
        return _empty()
    h = payload["hourly"]
    df = pd.DataFrame(h)
    df["timestamp"] = pd.to_datetime(df.pop("time"))  # requested in GMT
    return df.set_index("timestamp")


def _std_om_weather(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    s, c = _wind_components(df["wind_direction_10m"])
    out = pd.DataFrame({
        "temperature": df["temperature_2m"],
        "humidity": df["relative_humidity_2m"],
        "precipitation": df["precipitation"],
        "wind_speed": df["wind_speed_10m"],
        "wind_dir_sin": s, "wind_dir_cos": c,
        "pressure": df["pressure_msl"],
        "cloud_cover": df["cloud_cover"],
    }, index=df.index)
    return out.dropna(how="all")


def _std_om_air(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = pd.DataFrame({"pm2_5": df["pm2_5"], "pm10": df["pm10"], "uv_index": df["uv_index"]}, index=df.index)
    out["aqi"] = us_aqi(out["pm2_5"], out["pm10"])
    return out.dropna(how="all")


def open_meteo_weather(start: date, end: date) -> pd.DataFrame:
    """Hourly reanalysis weather between two dates (archive lags a few days)."""
    p = {"latitude": CITY.lat, "longitude": CITY.lon, "hourly": OM_WEATHER_VARS, "timezone": "GMT",
         "wind_speed_unit": "ms", "start_date": str(start), "end_date": str(end)}
    df = _std_om_weather(_om_frame(_get("https://archive-api.open-meteo.com/v1/archive", p, timeout=90)))
    return df[df.index <= _now_hour()]


def open_meteo_weather_recent(past_days: int = 7) -> pd.DataFrame:
    """Recent observed-analysis hours from the forecast API (future hours are dropped)."""
    p = {"latitude": CITY.lat, "longitude": CITY.lon, "hourly": OM_WEATHER_VARS, "timezone": "GMT",
         "wind_speed_unit": "ms", "past_days": min(past_days, 92), "forecast_days": 1}
    df = _std_om_weather(_om_frame(_get("https://api.open-meteo.com/v1/forecast", p)))
    return df[df.index <= _now_hour()]


def open_meteo_air(start: date, end: date) -> pd.DataFrame:
    p = {"latitude": CITY.lat, "longitude": CITY.lon, "hourly": OM_AIR_VARS, "timezone": "GMT",
         "start_date": str(start), "end_date": str(end)}
    df = _std_om_air(_om_frame(_get("https://air-quality-api.open-meteo.com/v1/air-quality", p, timeout=90)))
    return df[df.index <= _now_hour()]  # the API also returns forecast hours for today


def open_meteo_air_recent(past_days: int = 7) -> pd.DataFrame:
    p = {"latitude": CITY.lat, "longitude": CITY.lon, "hourly": OM_AIR_VARS, "timezone": "GMT",
         "past_days": min(past_days, 92), "forecast_days": 1}
    df = _std_om_air(_om_frame(_get("https://air-quality-api.open-meteo.com/v1/air-quality", p)))
    return df[df.index <= _now_hour()]


# ----------------------------------------------------------------------------- OpenWeather
def openweather_current() -> pd.DataFrame:
    if not KEYS.openweather:
        return _empty()
    d = _get("https://api.openweathermap.org/data/2.5/weather",
             {"lat": CITY.lat, "lon": CITY.lon, "appid": KEYS.openweather, "units": "metric"})
    if not d or "main" not in d:
        return _empty()
    ts = pd.Timestamp(datetime.fromtimestamp(d["dt"], tz=timezone.utc)).tz_localize(None).floor("h")
    wind = d.get("wind", {})
    s, c = _wind_components([wind.get("deg", np.nan)])
    rain = (d.get("rain") or {}).get("1h", 0.0)
    return pd.DataFrame({
        "temperature": [d["main"].get("temp")], "humidity": [d["main"].get("humidity")],
        "pressure": [d["main"].get("pressure")], "precipitation": [rain],
        "wind_speed": [wind.get("speed")], "wind_dir_sin": s, "wind_dir_cos": c,
        "cloud_cover": [(d.get("clouds") or {}).get("all")],
    }, index=pd.DatetimeIndex([ts], name="timestamp"))


def _ow_air_frame(payload) -> pd.DataFrame:
    if not payload or not payload.get("list"):
        return _empty()
    rows = [{"timestamp": pd.Timestamp(datetime.fromtimestamp(x["dt"], tz=timezone.utc)).tz_localize(None),
             "pm2_5": x["components"].get("pm2_5"), "pm10": x["components"].get("pm10"),
             "ow_index": x["main"].get("aqi")} for x in payload["list"]]
    df = pd.DataFrame(rows).set_index("timestamp")
    df.index = df.index.floor("h")
    df = df.groupby(level=0).mean()
    df["aqi"] = us_aqi(df["pm2_5"], df["pm10"])
    return df


def openweather_air_current() -> pd.DataFrame:
    if not KEYS.openweather:
        return _empty()
    return _ow_air_frame(_get("https://api.openweathermap.org/data/2.5/air_pollution",
                              {"lat": CITY.lat, "lon": CITY.lon, "appid": KEYS.openweather}))


def openweather_air_history(start: datetime, end: datetime, max_failures: int = 2) -> pd.DataFrame:
    """History endpoint, read newest first in 3-day chunks. Longer or older requests can hang until
    they time out, so stop after `max_failures` failed chunks in a row and keep what was received."""
    if not KEYS.openweather:
        return _empty()
    frames, cur, failures = [], end, 0
    while cur > start and failures < max_failures:
        prev = max(cur - timedelta(days=3), start)
        js = _get("https://api.openweathermap.org/data/2.5/air_pollution/history",
                  {"lat": CITY.lat, "lon": CITY.lon, "appid": KEYS.openweather,
                   "start": int(prev.replace(tzinfo=timezone.utc).timestamp()),
                   "end": int(cur.replace(tzinfo=timezone.utc).timestamp())}, retries=2, timeout=20)
        failures = failures + 1 if js is None else 0
        frames.append(_ow_air_frame(js))
        cur = prev
        time.sleep(0.5)  # free plan: 60 calls per minute
    if cur > start:
        log.warning("OpenWeather air history stopped at %s: older data is not being served", cur)
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames).groupby(level=0).mean() if frames else _empty()


# ----------------------------------------------------------------------------- AQICN
AQICN_MAX_KM = 50
AQICN_MAX_AGE = pd.Timedelta(hours=24)


def _km(lat1, lon1, lat2, lon2) -> float:
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * 6371 * np.arcsin(np.sqrt(a)))


def aqicn_current() -> pd.DataFrame:
    """AQICN reports AQI sub-indices (not concentrations); we keep the overall AQI only.
    "Nearest station" can be in another country (Karachi -> Delhi) or offline for months, so
    readings from stations more than 50 km away or more than 24 h old are rejected."""
    if not KEYS.aqicn:
        return _empty()
    station = CITY.aqicn_station if CITY.aqicn_station != "geo" else f"geo:{CITY.lat};{CITY.lon}"
    d = _get(f"https://api.waqi.info/feed/{station}/", {"token": KEYS.aqicn})
    if not d or d.get("status") != "ok":
        return _empty()
    data = d["data"]
    try:
        aqi_val = float(data["aqi"])
    except (TypeError, ValueError):  # "-" when the station is offline
        return _empty()
    t = data.get("time", {})
    ts = pd.Timestamp(t["iso"]).tz_convert("UTC").tz_localize(None).floor("h") if t.get("iso") else _now_hour()
    city = data.get("city") or {}
    geo = city.get("geo") or []
    dist = _km(CITY.lat, CITY.lon, float(geo[0]), float(geo[1])) if len(geo) == 2 else np.inf
    if dist > AQICN_MAX_KM or not (_now_hour() - AQICN_MAX_AGE <= ts <= _now_hour()):
        log.warning("AQICN station %s rejected: %.0f km away, reading from %s", city.get("name"), dist, ts)
        return _empty()
    return pd.DataFrame({"aqi": [aqi_val]}, index=pd.DatetimeIndex([ts], name="timestamp"))


def _now_hour() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h")

