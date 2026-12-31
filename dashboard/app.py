"""AgentWeather dashboard (Streamlit). Reads everything from the Feature Store; never trains or
loads models, so it stays light enough for Streamlit Community Cloud / Hugging Face Spaces.

    streamlit run dashboard/app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:  # Streamlit Cloud secrets -> env vars before the package reads its config
    for k, v in st.secrets.items():
        if isinstance(v, str):
            os.environ.setdefault(k, v)
except Exception:
    pass

from agentweather.alerts import LEVELS, evaluate_alert_quality  # noqa: E402
from agentweather.aqi import aqi_category  # noqa: E402
from agentweather.config import CITY, FG, TARGETS  # noqa: E402
from agentweather.store import get_store  # noqa: E402

st.set_page_config(page_title=f"AgentWeather {CITY.name}", layout="wide")
LEVEL_COLORS = {"advisory": "#b7791f", "warning": "#c2570c", "danger": "#b42318"}
OBSERVED, FORECAST = "#8a94a0", "#1d5b8f"
NAMES = {"aqi": "AQI", "temperature": "Temperature (°C)", "precipitation": "Rain (mm)", "rain": "Chance of rain",
         "humidity": "Humidity (%)", "uv_index": "UV index", "wind_speed": "Wind speed (m/s)",
         "wind_direction": "Wind direction (°)", "wind_dir_sin": "Wind direction (sin)",
         "wind_dir_cos": "Wind direction (cos)", "pm2_5": "PM2.5 (µg/m³)"}
TZ = CITY.timezone


@st.cache_data(ttl=600, show_spinner="Loading from the feature store")
def _load(name: str, days: int | None, event_time: str) -> pd.DataFrame:
    start = pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timedelta(days=days) if days else None
    return get_store().read(FG[name], start=start, event_time=event_time)


def load(name: str, days: int | None = None, event_time: str = "timestamp") -> pd.DataFrame:
    try:
        return _load(name, days, event_time)
    except Exception as exc:  # not cached, so the next page load tries again
        st.warning(f"Could not read {FG[name]}: {exc}")
        return pd.DataFrame()


def local(ts) -> pd.Series:
    return pd.to_datetime(ts).dt.tz_localize("UTC").dt.tz_convert(TZ)


def label(name: str) -> str:
    return NAMES.get(name, name)


def compass(deg: float) -> str:
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((deg + 22.5) % 360 // 45)]


feats = load("features", days=400)
ledger = load("ledger", days=10, event_time="run_time")
runs = load("ledger_runs", days=30, event_time="run_time")
alerts = load("alerts", days=30, event_time="created_at")
reports = load("reports", days=30, event_time="created_at")
calls = load("calls", days=14)
failures = load("failures", days=30)
drift = load("drift", days=30)
mmetrics = load("model_metrics", event_time="trained_at")
shap_imp = load("shap", event_time="trained_at")
shap_s = load("shap_samples", days=7, event_time="trained_at")

st.title(f"{CITY.name} weather and air quality")
st.write("AgentWeather forecasts the next 24 hours and updates itself through the day.")
if feats.empty:
    st.error("No data yet. Run the backfill and feature pipeline (see README).")
    st.stop()
feats = feats.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
latest_run = ledger["run_id"].iloc[ledger["run_time"].argmax()] if not ledger.empty else None
fc = ledger[ledger["run_id"] == latest_run].pivot_table(index="forecast_time", columns="target", values="value") if latest_run else pd.DataFrame()
now_obs = feats.iloc[-1]
st.caption(f"Latest reading: {local(pd.Series([now_obs['timestamp']])).iloc[0]:%a %d %b, %H:%M} (Karachi time)"
           if TZ == "Asia/Karachi" else
           f"Latest reading: {local(pd.Series([now_obs['timestamp']])).iloc[0]:%a %d %b, %H:%M} ({TZ})")

tab_fc, tab_agents, tab_models, tab_eda, tab_drift = st.tabs(
    ["Forecast", "Agents", "Models", "Past data", "Drift"])

# Forecast
with tab_fc:
    active = alerts[alerts["run_id"] == alerts.loc[alerts["created_at"].idxmax(), "run_id"]] if not alerts.empty else pd.DataFrame()
    if not active.empty and not runs.empty and alerts["created_at"].max() < runs["run_time"].max():
        active = pd.DataFrame()  # latest agent run raised no alerts
    if not active.empty:
        active = active.sort_values("level", key=lambda s: -s.map(LEVELS))
    for _, a in active.iterrows():
        st.markdown(f"<div style='padding:.6rem 1rem;border-left:4px solid {LEVEL_COLORS[a['level']]};"
                    f"background:rgba(127,127,127,.08);margin-bottom:.4rem'><b>{a['level'].capitalize()}: {a['hazard']}</b><br>"
                    f"{a['general_public']}</div>", unsafe_allow_html=True)

    if fc.empty:
        st.info("No forecasts yet. The agents have not run.")
    else:
        cols = st.columns(3) + st.columns(3)
        wd = float(fc["wind_direction"].iloc[-1]) if "wind_direction" in fc else 0.0
        cards = [
            ("AQI", f"{fc['aqi'].max():.0f}", f"Highest, {aqi_category(fc['aqi'].max())}"),
            ("Temperature", f"{fc['temperature'].min():.0f}–{fc['temperature'].max():.0f} °C", "Lowest to highest"),
            ("Rain", f"{fc['precipitation'].sum():.1f} mm", f"Chance up to {fc['rain'].max():.0%}"),
            ("Humidity", f"{fc['humidity'].min():.0f}–{fc['humidity'].max():.0f} %", "Lowest to highest"),
            ("UV index", f"{fc['uv_index'].max():.1f}", "Highest"),
            ("Wind", f"{fc['wind_speed'].max():.1f} m/s", f"Highest, from {compass(wd)}"),
        ]
        for c, (name, val, sub) in zip(cols, cards):
            c.metric(name, val)
            c.caption(sub)

        hist = feats[feats["timestamp"] >= feats["timestamp"].max() - pd.Timedelta(hours=48)]
        panels = [(m, label(m)) for m in ("aqi", "temperature", "precipitation", "rain", "humidity", "uv_index",
                                          "wind_speed", "wind_direction")]
        grid = st.columns(2)
        for i, (m, title) in enumerate(panels):
            fig = go.Figure()
            if m == "wind_direction":
                obs_y = (np.degrees(np.arctan2(hist["wind_dir_sin"], hist["wind_dir_cos"])) + 360) % 360
                mode = "markers"
            else:
                obs_y, mode = hist[m], "lines"
            fig.add_scatter(x=local(hist["timestamp"]), y=obs_y, name="Observed", mode=mode, line=dict(color=OBSERVED), marker=dict(color=OBSERVED))
            fig.add_scatter(x=local(pd.Series(fc.index)), y=fc[m], name="Forecast", mode=mode,
                            line=dict(color=FORECAST, width=3), marker=dict(color=FORECAST))
            if m == "rain":
                fig.update_yaxes(tickformat=".0%", range=[0, 1])
            fig.update_layout(title=title, height=260, margin=dict(l=10, r=10, t=40, b=10), showlegend=(i == 0),
                              legend=dict(orientation="h", y=1.15))
            grid[i % 2].plotly_chart(fig, width="stretch")

    st.subheader("Weather report")
    if reports.empty:
        st.info("No report yet.")
    else:
        r = reports.sort_values("created_at").iloc[-1]
        st.markdown(f"### {r['headline']}")
        st.write(r["body"])
        st.caption(f"Written {local(pd.Series([r['created_at']])).iloc[0]:%a %d %b, %H:%M} by {r['source'].split('/')[-1]}")

# Agents
with tab_agents:
    st.subheader("Current alerts")
    if active.empty:
        st.success("No hazards forecast in the next 24 hours.")
    else:
        for _, a in active.iterrows():
            with st.expander(f"{a['level'].capitalize()}: {a['hazard']} (peak {a['peak_value']})", expanded=True):
                c1, c2, c3 = st.columns(3)
                c1.markdown(f"**General public**\n\n{a['general_public']}")
                c2.markdown(f"**Sensitive groups**\n\n{a['sensitive_groups']}")
                c3.markdown(f"**Outdoor workers**\n\n{a['outdoor_workers']}")

    c1, c2, c3, c4 = st.columns(4)
    n_calls = len(calls)
    ok = int((calls["status"] == "success").sum()) if n_calls else 0
    c1.metric("AI calls, last 14 days", n_calls)
    c2.metric("Success rate", f"{ok / n_calls:.0%}" if n_calls else "n/a")
    c3.metric("Typical response time", f"{calls.loc[calls['status'] == 'success', 'latency_ms'].median():.0f} ms" if ok else "n/a")
    q = evaluate_alert_quality(alerts, feats)
    c4.metric("Alert precision", f"{q['precision']:.0%}" if q and pd.notna(q.get("precision")) else "n/a",
              help="Share of finished alerts whose hazard was actually observed (±3h)")
    if q:
        recall = f"{q['recall']:.0%}" if pd.notna(q.get("recall")) else "n/a"
        st.caption(f"{q['alerts_evaluated']} finished alerts checked, {q['true_alerts']} confirmed. "
                   f"{q['hazard_days_alerted']} of {q['hazard_days_observed']} hazard days had an alert in advance "
                   f"(recall {recall}).")

    st.subheader("Agent runs")
    if not runs.empty:
        r = runs.sort_values("run_time", ascending=False).head(48).copy()
        r["run_time"] = local(r["run_time"])
        st.dataframe(r[["run_time", "run_id", "model_version", "max_alert_level", "new_alerts", "report_id",
                        "drift_detected", "llm_calls", "llm_failures", "errors"]], width="stretch", hide_index=True)
    st.subheader("Alert history")
    if not alerts.empty:
        h = alerts.sort_values("created_at", ascending=False).drop_duplicates("alert_id")
        st.dataframe(h[["created_at", "level", "hazard", "peak_value", "start_time", "end_time", "message_source"]],
                     width="stretch", hide_index=True)
    st.subheader("AI call log")
    if n_calls:
        st.dataframe(calls.sort_values("timestamp", ascending=False)[
            ["timestamp", "agent", "model", "status", "attempt", "latency_ms", "prompt", "response"]].head(200),
            width="stretch", hide_index=True)
    st.subheader("Failed AI calls")
    if failures.empty:
        st.success("No AI calls have failed.")
    else:
        st.bar_chart(failures.groupby([failures["timestamp"].dt.date, "status"]).size().unstack(fill_value=0))
        st.dataframe(failures.sort_values("timestamp", ascending=False)[["timestamp", "agent", "model", "status", "error"]],
                     width="stretch", hide_index=True)

# Models
with tab_models:
    if mmetrics.empty:
        st.info("No training runs yet.")
    else:
        last = mmetrics[mmetrics["trained_at"] == mmetrics["trained_at"].max()]
        st.caption(f"Last trained {local(last['trained_at']).iloc[0]:%a %d %b, %H:%M} (reason: {last['reason'].iloc[0]}). "
                   f"{int(last['n_train'].iloc[0]):,} hours for training, {int(last['n_val'].iloc[0]):,} for testing. "
                   f"Model version {int(last['registered_version'].iloc[0])}.")
        metric = st.selectbox("Score", ["rmse", "mae", "r2"], index=0)
        piv = last.pivot_table(index="target", columns="model", values=metric)
        st.dataframe(piv.style.format("{:.3f}").highlight_min(axis=1, color="#2e7d3240") if metric != "r2"
                     else piv.style.format("{:.3f}").highlight_max(axis=1, color="#2e7d3240"), width="stretch")
        skill = (1 - last.pivot_table(index="target", columns="model", values="rmse").div(
            last[last["model"] == "naive"].set_index("target")["rmse"], axis=0)).drop(columns="naive", errors="ignore")
        st.plotly_chart(px.imshow(skill, text_auto=".0%", color_continuous_scale="RdYlGn", zmin=-0.5, zmax=0.5,
                                  aspect="auto", height=420,
                                  title="Improvement over the naive baseline (higher is better)"),
                        width="stretch")
        hist = mmetrics.groupby(["trained_at", "target"])["rmse"].min().reset_index()
        st.plotly_chart(px.line(hist, x="trained_at", y="rmse", color="target", markers=True, log_y=True,
                                title="Lowest test error (RMSE) in each training run"), width="stretch")

    st.subheader("What drives the forecast (SHAP, Random Forest)")
    if shap_imp.empty:
        st.info("No SHAP values yet.")
    else:
        run = shap_imp.loc[shap_imp["trained_at"].idxmax(), "run_id"]
        tgt = st.selectbox("Forecast", TARGETS, key="shap_tgt", format_func=label)
        imp = shap_imp[(shap_imp["run_id"] == run) & (shap_imp["target"] == tgt)].sort_values("mean_abs_shap")
        st.plotly_chart(px.bar(imp.tail(15), x="mean_abs_shap", y="feature", orientation="h",
                               title=f"Most important inputs for {label(tgt)}"), width="stretch")
        ss = shap_s if shap_s.empty else shap_s[(shap_s["run_id"] == run) & (shap_s["target"] == tgt)].copy()
        if not ss.empty:
            ss["norm_value"] = ss.groupby("feature")["feature_value"].transform(
                lambda v: (v - v.min()) / (v.max() - v.min() + 1e-9))
            order = imp.sort_values("mean_abs_shap")["feature"].tolist()
            order = [f for f in order if f in set(ss["feature"])]
            ss["y"] = ss["feature"].map({f: i for i, f in enumerate(order)}) + np.random.default_rng(0).uniform(-0.3, 0.3, len(ss))
            fig = px.scatter(ss, x="shap_value", y="y", color="norm_value", color_continuous_scale="Bluered",
                             hover_data=["feature", "feature_value"], title="Effect of each input on the forecast")
            fig.update_traces(marker=dict(size=5, opacity=0.6))
            fig.update_yaxes(tickvals=list(range(len(order))), ticktext=order, title=None)
            fig.update_layout(height=420, coloraxis_colorbar=dict(title="value", tickvals=[0, 1], ticktext=["low", "high"]))
            fig.add_vline(x=0, line_color="#888")
            st.plotly_chart(fig, width="stretch")
            st.caption("Points to the right of zero push the forecast up. The colour shows whether the input was low or high.")

# EDA
with tab_eda:
    eda = feats.copy()
    eda["local"] = local(eda["timestamp"])
    eda["wind_direction"] = (np.degrees(np.arctan2(eda["wind_dir_sin"], eda["wind_dir_cos"])) + 360) % 360
    m = st.selectbox("Metric", ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed", "wind_direction", "pm2_5"], format_func=label)
    st.caption(f"{len(eda):,} hourly rows, {eda['timestamp'].min():%d %b %Y} to {eda['timestamp'].max():%d %b %Y}")
    d = eda[m].describe()
    c = st.columns(6)
    for col, k in zip(c, ["mean", "std", "min", "50%", "max"]):
        col.metric({"mean": "Average", "std": "Spread (std)", "min": "Lowest", "50%": "Median", "max": "Highest"}[k], f"{d[k]:.1f}")
    if f"imp_{m}" in eda:
        c[5].metric("Filled gaps", f"{eda[f'imp_{m}'].mean():.1%}")
    st.plotly_chart(px.line(eda.set_index("local")[m].resample("D").agg(["mean", "min", "max"]).reset_index(),
                            x="local", y=["mean", "min", "max"], title=f"{label(m)} by day"), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(eda, x=m, nbins=60, title="Distribution"), width="stretch")
    eda["hour_local"] = eda["local"].dt.hour
    eda["month"] = eda["local"].dt.month
    b.plotly_chart(px.box(eda, x="hour_local", y=m, title="By hour of the day", points=False), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.box(eda, x="month", y=m, title="By month", points=False), width="stretch")
    lags = list(range(1, 73))
    acf = [eda[m].autocorr(l) for l in lags]
    b.plotly_chart(px.bar(x=lags, y=acf, labels={"x": "lag (h)", "y": "autocorrelation"}, title="Similarity to earlier hours (autocorrelation)"),
                   width="stretch")
    corr_cols = ["aqi", "pm2_5", "temperature", "humidity", "precipitation", "uv_index", "wind_speed", "pressure", "cloud_cover"]
    st.plotly_chart(px.imshow(eda[corr_cols].corr(), text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1,
                              aspect="auto", height=480, title="How the metrics move together (correlation)"), width="stretch")
    if any(c.startswith("imp_") for c in eda):
        miss = eda.set_index("local")[[c for c in eda if c.startswith("imp_")]].resample("W").mean()
        st.plotly_chart(px.area(miss, title="Share of filled hours per week"), width="stretch")

# Drift
with tab_drift:
    if drift.empty:
        st.info("No drift checks yet.")
    else:
        det = drift[drift["detected"] == 1].sort_values("timestamp", ascending=False)
        c1, c2, c3 = st.columns(3)
        c1.metric("Drift checks, last 30 days", len(drift))
        c2.metric("Drift found", len(det))
        c3.metric("Retraining started", det.loc[det["action_taken"].str.contains("retrain_dispatched|retrain_requested"), "run_id"].nunique())
        st.subheader("Drift events")
        st.dataframe(det[["timestamp", "metric", "drift_type", "score", "threshold", "action_taken", "details"]],
                     width="stretch", hide_index=True)
        for kind, title in [("data", "Data drift score (PSI)"), ("model", "Live error compared with training error")]:
            k = drift[drift["drift_type"] == kind].sort_values("timestamp")
            if k.empty:
                continue
            fig = px.line(k, x="timestamp", y="score", color="metric", title=title, markers=True)
            if kind == "model":
                fig.add_hline(y=float(k["threshold"].iloc[-1]), line_dash="dash", annotation_text="threshold")
            st.plotly_chart(fig, width="stretch")
    st.subheader("Forecast compared with what happened")
    if not ledger.empty:
        lg = ledger.sort_values("run_time").drop_duplicates(["target", "forecast_time"], keep="first")
        tgt = st.selectbox("Target", ["aqi", "temperature", "humidity", "uv_index", "wind_speed", "precipitation"], key="fva", format_func=label)
        x = lg[lg["target"] == tgt].merge(feats[["timestamp", tgt]], left_on="forecast_time", right_on="timestamp", how="left")
        fig = go.Figure()
        fig.add_scatter(x=x["forecast_time"], y=x["value"], name="Forecast", line=dict(color=FORECAST))
        fig.add_scatter(x=x["forecast_time"], y=x[tgt], name="Actual", line=dict(color=OBSERVED))
        st.plotly_chart(fig, width="stretch")

st.divider()
st.caption("Built by Muhammad Ramzan for the 10Pearls Shine internship. "
           "[GitHub](https://github.com/ramzanmuqarab05/AgentWeather) | [Email](mailto:ramzanmuqarab05@gmail.com) | [LinkedIn](https://www.linkedin.com/in/muhammad-ramzan-b16860369) | [Instagram](https://www.instagram.com/btw.mrkhan)")
