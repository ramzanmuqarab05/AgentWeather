"""Feature pipeline: fetch -> fuse -> impute -> features (+24h-shifted targets) -> Feature Store.

    python -m agentweather.feature_pipeline --mode hourly          # every hour (GitHub Actions)
    python -m agentweather.feature_pipeline --mode backfill --days 365

Both modes run exactly the same fuse/impute/feature code; only the time range and the source
endpoints differ (history endpoints for backfill, live endpoints for hourly).
The newest 24 rows never have targets (their future is unknown) and are used only for forecasting.
"""
from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta, timezone

import pandas as pd

from . import sources
from .config import FG
from .features import build_features, fuse, impute, raw_long
from .store import get_store

log = logging.getLogger("feature_pipeline")
LIVE_ONLY_SOURCES = {"openweather", "aqicn"}


def _combine(primary: pd.DataFrame, secondary: pd.DataFrame) -> pd.DataFrame:
    if primary.empty:
        return secondary
    if secondary.empty:
        return primary
    return primary.combine_first(secondary)


def collect_backfill(days: int) -> dict[str, pd.DataFrame]:
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    start = (now - timedelta(days=days)).date()
    archive_end = (now - timedelta(days=6)).date()
    log.info("Backfill %s -> %s", start, now)
    weather = _combine(sources.open_meteo_weather(start, archive_end),          # ERA5 reanalysis
                       sources.open_meteo_weather_recent(past_days=min(days, 14)))  # last days
    air = sources.open_meteo_air(start, now.date())
    ow_air = sources.openweather_air_history(datetime.combine(start, datetime.min.time()), now)
    return {"open_meteo": weather, "open_meteo_air": air, "openweather_air": ow_air}


def collect_hourly(store) -> dict[str, pd.DataFrame]:
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    ow_air = _combine(sources.openweather_air_current(),
                      sources.openweather_air_history(now - timedelta(days=7), now))
    srcs = {
        "open_meteo": sources.open_meteo_weather_recent(past_days=7),
        "open_meteo_air": sources.open_meteo_air_recent(past_days=7),
        "openweather": sources.openweather_current(),
        "openweather_air": ow_air,
        "aqicn": sources.aqicn_current(),
    }
    # live-only sources have no history endpoint: re-use what earlier hourly runs stored
    prev = store.read(FG["raw"], start=now - timedelta(days=7))
    if not prev.empty:
        for name in LIVE_ONLY_SOURCES:
            old = prev[prev["source"] == name].drop(columns=["source"]).set_index("timestamp")
            old = old[[c for c in old.columns if old[c].notna().any()]]
            if not old.empty:
                srcs[name] = _combine(srcs[name], old)
    return srcs


def run(mode: str = "hourly", days: int = 365, store=None) -> dict:
    store = store or get_store()
    srcs = collect_backfill(days) if mode == "backfill" else collect_hourly(store)
    status = {k: int(len(v)) for k, v in srcs.items()}
    log.info("Rows per source: %s", status)
    raw = raw_long(srcs)
    if raw.empty:
        raise RuntimeError("All data sources failed; nothing to ingest")

    obs = fuse(raw)
    obs_imp = impute(obs)
    feats = build_features(obs_imp)
    if mode == "hourly":  # rows with complete 7-day context; also completes targets of rows T-48..T-24
        feats = feats.iloc[-72:]
        raw = raw[raw["timestamp"] >= feats.index.min() - pd.Timedelta(hours=24)]
    feats = feats.reset_index()
    feats["ingested_at"] = pd.Timestamp.now(tz="UTC").tz_localize(None)

    store.insert(FG["raw"], raw, primary_key=["timestamp", "source"], event_time="timestamp",
                 description="Raw hourly observations per source (OpenWeather, AQICN, Open-Meteo)",
                 wait=(mode == "backfill"))
    store.insert(FG["features"], feats, primary_key=["timestamp"], event_time="timestamp",
                 description="Fused, imputed hourly features with 24h-ahead targets", wait=True)
    imputed_share = {c.replace("imp_", ""): round(float(feats[c].mean()), 3) for c in feats if c.startswith("imp_")}
    summary = {"mode": mode, "rows": len(feats), "from": str(feats["timestamp"].min()),
               "to": str(feats["timestamp"].max()), "sources": status, "imputed_share": imputed_share}
    log.info("Feature pipeline done: %s", summary)
    return summary


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["hourly", "backfill"], default="hourly")
    ap.add_argument("--days", type=int, default=365)
    a = ap.parse_args()
    print(run(a.mode, a.days))


if __name__ == "__main__":
    main()
