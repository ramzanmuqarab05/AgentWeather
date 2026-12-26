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

st.set_page_config(page_title=f"AgentWeather · {CITY.name}", page_icon="🌤️", layout="wide")
LEVEL_COLORS = {"advisory": "#d4a017", "warning": "#e8730c", "danger": "#c0392b"}
TZ = CITY.timezone


@st.cache_data(ttl=600, show_spinner="Loading from the feature store…")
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

st.title(f"🌤️ AgentWeather — {CITY.name}")
if feats.empty:
    st.error("No data yet. Run the backfill and feature pipeline (see README).")
    st.stop()
feats = feats.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
latest_run = ledger["run_id"].iloc[ledger["run_time"].argmax()] if not ledger.empty else None
fc = ledger[ledger["run_id"] == latest_run].pivot_table(index="forecast_time", columns="target", values="value") if latest_run else pd.DataFrame()
now_obs = feats.iloc[-1]
st.caption(f"Latest observation {local(pd.Series([now_obs['timestamp']])).iloc[0]:%a %d %b %H:%M} · "
           f"forecast run {latest_run or '—'} · times shown in {TZ}")

tab_fc, tab_agents, tab_models, tab_eda, tab_drift = st.tabs(
    ["📈 Forecast & report", "🤖 Agent activity", "🧠 Models & SHAP", "🔎 EDA", "🛰️ Drift & monitoring"])

# ============================================================================ forecast
with tab_fc:
    active = alerts[alerts["run_id"] == alerts.loc[alerts["created_at"].idxmax(), "run_id"]] if not alerts.empty else pd.DataFrame()
    if not active.empty and not runs.empty and alerts["created_at"].max() < runs["run_time"].max():
        active = pd.DataFrame()  # latest agent run raised no alerts
    if not active.empty:
        active = active.sort_values("level", key=lambda s: -s.map(LEVELS))
    for _, a in active.iterrows():
        st.markdown(f"<div style='padding:.6rem 1rem;border-left:6px solid {LEVEL_COLORS[a['level']]};"
                    f"background:rgba(127,127,127,.08);margin-bottom:.4rem'><b>{a['level'].upper()} · {a['hazard']}</b> — "
                    f"{a['general_public']}</div>", unsafe_allow_html=True)

    if fc.empty:
        st.info("No forecasts yet — the agent graph has not run.")
    else:
        cols = st.columns(6)
        wd = float(fc["wind_direction"].iloc[-1]) if "wind_direction" in fc else 0.0
        cards = [
            ("AQI", f"{fc['aqi'].max():.0f}", f"24h peak · {aqi_category(fc['aqi'].max())}"),
            ("Temperature", f"{fc['temperature'].min():.0f}–{fc['temperature'].max():.0f} °C", "24h range"),
            ("Precipitation", f"{fc['precipitation'].sum():.1f} mm", f"rain probability up to {fc['rain'].max():.0%}"),
            ("Humidity", f"{fc['humidity'].min():.0f}–{fc['humidity'].max():.0f} %", "24h range"),
            ("UV Index", f"{fc['uv_index'].max():.1f}", "24h peak"),
            ("Wind", f"{fc['wind_speed'].max():.1f} m/s", f"max · from {compass(wd)} ({wd:.0f}°)"),
        ]
        for c, (label, val, sub) in zip(cols, cards):
            c.metric(label, val)
            c.caption(sub)

        hist = feats[feats["timestamp"] >= feats["timestamp"].max() - pd.Timedelta(hours=48)]
        panels = [("aqi", "AQI"), ("temperature", "Temperature (°C)"), ("precipitation", "Precipitation (mm/h)"),
                  ("rain", "Rain probability"), ("humidity", "Humidity (%)"), ("uv_index", "UV Index"),
                  ("wind_speed", "Wind speed (m/s)"), ("wind_direction", "Wind direction (°)")]
        grid = st.columns(2)
        for i, (m, title) in enumerate(panels):
            fig = go.Figure()
            if m == "wind_direction":
                obs_y = (np.degrees(np.arctan2(hist["wind_dir_sin"], hist["wind_dir_cos"])) + 360) % 360
                mode = "markers"
            else:
                obs_y, mode = hist[m], "lines"
            fig.add_scatter(x=local(hist["timestamp"]), y=obs_y, name="observed", mode=mode, line=dict(color="#888"))
            fig.add_scatter(x=local(pd.Series(fc.index)), y=fc[m], name="forecast", mode=mode,
                            line=dict(color="#1f77b4", width=3))
            if m == "rain":
                fig.update_yaxes(tickformat=".0%", range=[0, 1])
            fig.update_layout(title=title, height=260, margin=dict(l=10, r=10, t=40, b=10), showlegend=(i == 0),
                              legend=dict(orientation="h", y=1.15))
            grid[i % 2].plotly_chart(fig, width="stretch")

    st.subheader("📰 Weather report")
    if reports.empty:
        st.info("No report yet.")
    else:
        r = reports.sort_values("created_at").iloc[-1]
        st.markdown(f"### {r['headline']}")
        st.write(r["body"])
        st.caption(f"Written {local(pd.Series([r['created_at']])).iloc[0]:%a %d %b %H:%M} · trigger: {r['trigger']} · source: {r['source']}")

# ============================================================================ agents
with tab_agents:
    st.subheader("Active alerts by audience")
    if active.empty:
        st.success("No hazards forecast in the next 24 hours.")
    else:
        for _, a in active.iterrows():
            with st.expander(f"{a['level'].upper()} · {a['hazard']} (peak {a['peak_value']}) · {a['message_source']}", expanded=True):
                c1, c2, c3 = st.columns(3)
                c1.markdown(f"**General public**\n\n{a['general_public']}")
                c2.markdown(f"**Sensitive groups**\n\n{a['sensitive_groups']}")
                c3.markdown(f"**Outdoor workers**\n\n{a['outdoor_workers']}")

    c1, c2, c3, c4 = st.columns(4)
    n_calls = len(calls)
    ok = int((calls["status"] == "success").sum()) if n_calls else 0
    c1.metric("LLM calls (14d)", n_calls)
    c2.metric("Success rate", f"{ok / n_calls:.0%}" if n_calls else "—")
    c3.metric("Median latency", f"{calls.loc[calls['status'] == 'success', 'latency_ms'].median():.0f} ms" if ok else "—")
    q = evaluate_alert_quality(alerts, feats)
    c4.metric("Alert precision", f"{q['precision']:.0%}" if q and pd.notna(q.get("precision")) else "—",
              help="Share of finished alerts whose hazard was actually observed (±3h)")
    if q:
        recall = f"{q['recall']:.0%}" if pd.notna(q.get("recall")) else "—"
        st.caption(f"Alerts evaluated: {q['alerts_evaluated']} · confirmed: {q['true_alerts']} · "
                   f"hazard days observed: {q['hazard_days_observed']} · alerted in advance: "
                   f"{q['hazard_days_alerted']} (recall {recall})")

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
    st.subheader("LLM call log")
    if n_calls:
        st.dataframe(calls.sort_values("timestamp", ascending=False)[
            ["timestamp", "agent", "model", "status", "attempt", "latency_ms", "prompt", "response"]].head(200),
            width="stretch", hide_index=True)
    st.subheader("❌ Failed agent calls")
    if failures.empty:
        st.success("No failed LLM calls.")
    else:
        st.bar_chart(failures.groupby([failures["timestamp"].dt.date, "status"]).size().unstack(fill_value=0))
        st.dataframe(failures.sort_values("timestamp", ascending=False)[["timestamp", "agent", "model", "status", "error"]],
                     width="stretch", hide_index=True)

# ============================================================================ models
with tab_models:
    if mmetrics.empty:
        st.info("No training runs yet.")
    else:
        last = mmetrics[mmetrics["trained_at"] == mmetrics["trained_at"].max()]
        st.caption(f"Training run {last['run_id'].iloc[0]} · reason: {last['reason'].iloc[0]} · "
                   f"train rows {int(last['n_train'].iloc[0])} · validation rows {int(last['n_val'].iloc[0])} · "
                   f"registered version {int(last['registered_version'].iloc[0])}")
        metric = st.selectbox("Score", ["rmse", "mae", "r2"], index=0)
        piv = last.pivot_table(index="target", columns="model", values=metric)
        st.dataframe(piv.style.format("{:.3f}").highlight_min(axis=1, color="#2e7d3240") if metric != "r2"
                     else piv.style.format("{:.3f}").highlight_max(axis=1, color="#2e7d3240"), width="stretch")
        skill = (1 - last.pivot_table(index="target", columns="model", values="rmse").div(
            last[last["model"] == "naive"].set_index("target")["rmse"], axis=0)).drop(columns="naive", errors="ignore")
        st.plotly_chart(px.imshow(skill, text_auto=".0%", color_continuous_scale="RdYlGn", zmin=-0.5, zmax=0.5,
                                  aspect="auto", height=420,
                                  title="Skill vs naive baseline (1 − RMSE/RMSE_naive), higher is better"),
                        width="stretch")
        hist = mmetrics.groupby(["trained_at", "target"])["rmse"].min().reset_index()
        st.plotly_chart(px.line(hist, x="trained_at", y="rmse", color="target", markers=True, log_y=True,
                                title="Best validation RMSE per training run"), width="stretch")

    st.subheader("SHAP explanations (Random Forest)")
    if shap_imp.empty:
        st.info("No SHAP values yet.")
    else:
        run = shap_imp.loc[shap_imp["trained_at"].idxmax(), "run_id"]
        tgt = st.selectbox("Target", TARGETS, key="shap_tgt")
        imp = shap_imp[(shap_imp["run_id"] == run) & (shap_imp["target"] == tgt)].sort_values("mean_abs_shap")
        st.plotly_chart(px.bar(imp.tail(15), x="mean_abs_shap", y="feature", orientation="h",
                               title=f"Global importance — mean |SHAP| for {tgt}"), width="stretch")
        ss = shap_s if shap_s.empty else shap_s[(shap_s["run_id"] == run) & (shap_s["target"] == tgt)].copy()
        if not ss.empty:
            ss["norm_value"] = ss.groupby("feature")["feature_value"].transform(
                lambda v: (v - v.min()) / (v.max() - v.min() + 1e-9))
            order = imp.sort_values("mean_abs_shap")["feature"].tolist()
            order = [f for f in order if f in set(ss["feature"])]
            ss["y"] = ss["feature"].map({f: i for i, f in enumerate(order)}) + np.random.default_rng(0).uniform(-0.3, 0.3, len(ss))
            fig = px.scatter(ss, x="shap_value", y="y", color="norm_value", color_continuous_scale="Bluered",
                             hover_data=["feature", "feature_value"], title="SHAP beeswarm (colour = feature value, low→high)")
            fig.update_traces(marker=dict(size=5, opacity=0.6))
            fig.update_yaxes(tickvals=list(range(len(order))), ticktext=order, title=None)
            fig.update_layout(height=420, coloraxis_colorbar=dict(title="value", tickvals=[0, 1], ticktext=["low", "high"]))
            fig.add_vline(x=0, line_color="#888")
            st.plotly_chart(fig, width="stretch")
            st.caption("Points right of zero push the 24h-ahead forecast up; colour shows whether high or low feature values do it.")

# ============================================================================ EDA
with tab_eda:
    eda = feats.copy()
    eda["local"] = local(eda["timestamp"])
    eda["wind_direction"] = (np.degrees(np.arctan2(eda["wind_dir_sin"], eda["wind_dir_cos"])) + 360) % 360
    m = st.selectbox("Metric", ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed", "wind_direction", "pm2_5"])
    st.caption(f"{len(eda):,} hourly rows · {eda['timestamp'].min():%Y-%m-%d} → {eda['timestamp'].max():%Y-%m-%d}")
    d = eda[m].describe()
    c = st.columns(6)
    for col, k in zip(c, ["mean", "std", "min", "50%", "max"]):
        col.metric(k, f"{d[k]:.2f}")
    if f"imp_{m}" in eda:
        c[5].metric("imputed", f"{eda[f'imp_{m}'].mean():.1%}")
    st.plotly_chart(px.line(eda.set_index("local")[m].resample("D").agg(["mean", "min", "max"]).reset_index(),
                            x="local", y=["mean", "min", "max"], title=f"Daily {m}"), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(eda, x=m, nbins=60, title="Distribution"), width="stretch")
    eda["hour_local"] = eda["local"].dt.hour
    eda["month"] = eda["local"].dt.month
    b.plotly_chart(px.box(eda, x="hour_local", y=m, title="Diurnal profile (local hour)", points=False), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.box(eda, x="month", y=m, title="Seasonal profile (month)", points=False), width="stretch")
    lags = list(range(1, 73))
    acf = [eda[m].autocorr(l) for l in lags]
    b.plotly_chart(px.bar(x=lags, y=acf, labels={"x": "lag (h)", "y": "autocorrelation"}, title="Autocorrelation (lag 24 = naive baseline)"),
                   width="stretch")
    corr_cols = ["aqi", "pm2_5", "temperature", "humidity", "precipitation", "uv_index", "wind_speed", "pressure", "cloud_cover"]
    st.plotly_chart(px.imshow(eda[corr_cols].corr(), text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1,
                              aspect="auto", height=480, title="Correlation between metrics"), width="stretch")
    if any(c.startswith("imp_") for c in eda):
        miss = eda.set_index("local")[[c for c in eda if c.startswith("imp_")]].resample("W").mean()
        st.plotly_chart(px.area(miss, title="Share of imputed hours per week"), width="stretch")

# ============================================================================ drift
with tab_drift:
    if drift.empty:
        st.info("No drift checks yet.")
    else:
        det = drift[drift["detected"] == 1].sort_values("timestamp", ascending=False)
        c1, c2, c3 = st.columns(3)
        c1.metric("Drift checks (30d)", len(drift))
        c2.metric("Drift events", len(det))
        c3.metric("Retrains triggered", int(det["action_taken"].str.contains("retrain_dispatched|retrain_requested").sum()))
        st.subheader("Drift events")
        st.dataframe(det[["timestamp", "metric", "drift_type", "score", "threshold", "action_taken", "details"]],
                     width="stretch", hide_index=True)
        for kind, title in [("data", "Data drift — PSI vs calibrated threshold"), ("model", "Model drift — live RMSE / validation RMSE")]:
            k = drift[drift["drift_type"] == kind].sort_values("timestamp")
            if k.empty:
                continue
            fig = px.line(k, x="timestamp", y="score", color="metric", title=title, markers=True)
            if kind == "model":
                fig.add_hline(y=float(k["threshold"].iloc[-1]), line_dash="dash", annotation_text="threshold")
            st.plotly_chart(fig, width="stretch")
    st.subheader("Forecast vs actual (earliest issued forecast per hour)")
    if not ledger.empty:
        lg = ledger.sort_values("run_time").drop_duplicates(["target", "forecast_time"], keep="first")
        tgt = st.selectbox("Target", ["aqi", "temperature", "humidity", "uv_index", "wind_speed", "precipitation"], key="fva")
        x = lg[lg["target"] == tgt].merge(feats[["timestamp", tgt]], left_on="forecast_time", right_on="timestamp", how="left")
        fig = go.Figure()
        fig.add_scatter(x=x["forecast_time"], y=x["value"], name="forecast")
        fig.add_scatter(x=x["forecast_time"], y=x[tgt], name="actual")
        st.plotly_chart(fig, width="stretch")
