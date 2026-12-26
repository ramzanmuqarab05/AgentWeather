"""Drift statistics.

Data drift: Population Stability Index (PSI) between the training distribution of each monitored
feature and the live window. The reference is the SAME SEASON of the training data (+-30 days of
day-of-year), falling back to the whole training set when there is not enough seasonal history.
Thresholds are calibrated per feature from historical weeks (see calibrate_psi_thresholds), with
the classic PSI 0.25 'significant shift' level as a floor.

Model drift: ratio of recent live RMSE (forecasts in the ledger joined with the observations that
later arrived) to the champion model's validation RMSE for the same target.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MONITORED = ["aqi", "temperature", "humidity", "precipitation", "uv_index", "wind_speed", "pressure", "pm2_5"]


def reference_bins(df: pd.DataFrame, cols=MONITORED, n_bins: int = 10) -> dict:
    ref = {}
    for c in cols:
        x = df[c].dropna().to_numpy(dtype=float)
        if len(x) < 50:
            continue
        edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 3:  # near-constant (e.g. precipitation mostly 0): use value-based bins
            edges = np.unique(np.concatenate([[x.min()], np.quantile(x, [0.5, 0.9, 0.99]), [x.max()]]))
        if len(edges) < 2:
            continue
        edges[0], edges[-1] = -np.inf, np.inf
        counts = np.histogram(x, bins=edges)[0]
        ref[c] = {"edges": edges.tolist(), "props": (counts / counts.sum()).tolist(),
                  "mean": float(x.mean()), "std": float(x.std())}
    return ref


def seasonal_reference(train: pd.DataFrame, live_times: pd.DatetimeIndex, days: int = 30, min_rows: int = 24 * 14) -> dict | None:
    """Reference bins from training rows in the same season (day-of-year within +-days of the live
    window). Comparing a winter week to a whole year would flag 'drift' that is just seasonality."""
    if train is None or train.empty or len(live_times) == 0:
        return None
    doy = pd.DatetimeIndex(train.index).dayofyear.to_numpy()
    centre = int(pd.DatetimeIndex(live_times).dayofyear.to_numpy().mean())
    dist = np.abs(doy - centre)
    dist = np.minimum(dist, 365 - dist)
    in_window = (train.index >= live_times.min()) & (train.index <= live_times.max())
    sub = train[(dist <= days) & ~in_window]
    return reference_bins(sub) if len(sub) >= min_rows else None


def calibrate_psi_thresholds(train: pd.DataFrame, floor: float, window: int = 168, stride: int = 48,
                             q: float = 0.95) -> dict:
    """PSI over one autocorrelated week is noisy even when nothing changed. Score every historical
    week of the training data against its own seasonal reference and use the q-quantile as that
    feature's threshold (never below `floor`): drift = more unusual than 95% of past weeks."""
    scores: dict[str, list[float]] = {c: [] for c in MONITORED}
    for start in range(0, len(train) - window, stride):
        w = train.iloc[start:start + window]
        ref = seasonal_reference(train, w.index)
        if not ref:
            continue
        for c, r in ref.items():
            v = psi(r, w[c].to_numpy())
            if np.isfinite(v):
                scores[c].append(v)
    return {c: max(floor, float(np.quantile(v, q))) for c, v in scores.items() if len(v) >= 10}


def psi(ref: dict, live: np.ndarray, eps: float = 1e-4) -> float:
    live = np.asarray(live, dtype=float)
    live = live[~np.isnan(live)]
    if len(live) == 0:
        return float("nan")
    edges = np.array(ref["edges"], dtype=float)
    p = np.clip(np.array(ref["props"]), eps, None)
    q = np.clip(np.histogram(live, bins=edges)[0] / len(live), eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def recent_errors(ledger: pd.DataFrame, features: pd.DataFrame, window_hours: int, now: pd.Timestamp) -> pd.DataFrame:
    """Join the earliest-issued forecast for each (target, forecast_time) with the observation.
    Returns columns target, forecast_time, forecast, actual, error."""
    if ledger.empty or features.empty:
        return pd.DataFrame(columns=["target", "forecast_time", "forecast", "actual", "error"])
    lg = ledger[(ledger["forecast_time"] <= now) & (ledger["forecast_time"] > now - pd.Timedelta(hours=window_hours))]
    lg = lg.sort_values("run_time").drop_duplicates(["target", "forecast_time"], keep="first")
    obs = features.set_index("timestamp")
    rows = []
    for tgt, g in lg.groupby("target"):
        if tgt not in obs:
            continue
        actual = obs[tgt].reindex(g["forecast_time"]).to_numpy()
        rows.append(pd.DataFrame({"target": tgt, "forecast_time": g["forecast_time"].to_numpy(),
                                  "forecast": g["value"].to_numpy(), "actual": actual}))
    if not rows:
        return pd.DataFrame(columns=["target", "forecast_time", "forecast", "actual", "error"])
    out = pd.concat(rows).dropna(subset=["actual"])
    out["error"] = out["forecast"] - out["actual"]
    return out
