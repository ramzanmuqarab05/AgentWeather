"""The agentic layer: one LangGraph graph with four agents sharing state.

    load_context -> forecast_agent -> alert_agent -?-> report_agent -> drift_agent -> persist
                                                 \\______________________/

State shared between runs lives in the Forecast Ledger: `forecast_ledger` (every forecast) and
`forecast_ledger_runs` (one row per graph run: active alerts, last report time, last retrain
trigger, model version, errors). Each run starts by loading the previous ledger state.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any, TypedDict

import joblib
import numpy as np
import pandas as pd
import requests
from langgraph.graph import END, START, StateGraph

from ..alerts import LEVELS, evaluate_rules, local_time, template_messages
from ..aqi import aqi_category
from ..config import (CITY, DATA_DRIFT_PSI_THRESHOLD, DRIFT_WINDOW_HOURS, FG, HORIZON, KEYS,
                      MODEL_DRIFT_RATIO_THRESHOLD, MODEL_DRIFT_WINDOW_HOURS, RETRAIN_COOLDOWN_HOURS,
                      TARGETS, TRAIN_WORKFLOW_FILE)
from ..drift import psi, recent_errors, seasonal_reference
from ..llm import AgentLog, call_llm, parse_json
from ..store import get_store

log = logging.getLogger("agents")


class WeatherState(TypedDict, total=False):
    run_id: str
    run_time: pd.Timestamp
    force_report: bool
    features: pd.DataFrame
    bundle: dict
    model_version: int
    previous: dict
    forecast: pd.DataFrame          # index forecast_time, columns targets + wind_direction
    alerts: list[dict]
    new_alerts: list[dict]
    report: dict | None
    drift_events: list[dict]
    retrain_triggered: bool
    errors: list[str]
    agent_log: Any


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


# ----------------------------------------------------------------------------- nodes
def load_context(state: WeatherState) -> dict:
    store = get_store()
    run_time = state.get("run_time") or _now()
    feats = store.read(FG["features"], start=run_time - timedelta(hours=DRIFT_WINDOW_HOURS + 72))
    feats = feats.sort_values("timestamp").drop_duplicates("timestamp", keep="last") if not feats.empty else feats
    latest = store.latest_model()
    bundle, version = (joblib.load(Path(latest[0]) / "bundle.joblib"), latest[1].get("version")) if latest else (None, None)
    runs = store.read(FG["ledger_runs"], event_time="run_time")
    previous = {}
    if not runs.empty:
        last = runs.sort_values("run_time").iloc[-1]
        previous = {k: last[k] for k in runs.columns}
        previous["active_alert_ids"] = json.loads(previous.get("active_alert_ids") or "[]")
    errors = [] if bundle is not None else ["no registered model - run the training pipeline"]
    if feats.empty:
        errors.append("no features in the store - run the feature pipeline")
    return {"run_time": run_time, "features": feats, "bundle": bundle, "model_version": version,
            "previous": previous, "errors": errors, "alerts": [], "new_alerts": [], "report": None,
            "drift_events": [], "retrain_triggered": False}


def forecast_agent(state: WeatherState) -> dict:
    """Latest features + best model -> next 24 hourly forecasts per target -> Forecast Ledger."""
    feats, bundle = state["features"], state["bundle"]
    if bundle is None or feats.empty:
        return {"forecast": pd.DataFrame()}
    frame = feats.set_index("timestamp")
    frame = frame.reindex(pd.date_range(frame.index.min(), frame.index.max(), freq="h", name="timestamp"))
    frame = frame.interpolate(limit_direction="both")
    rows = np.arange(len(frame) - HORIZON, len(frame))  # newest 24 rows: no target yet
    ftimes = frame.index[rows] + pd.Timedelta(hours=HORIZON)
    out = pd.DataFrame(index=pd.DatetimeIndex(ftimes, name="forecast_time"))
    families, errors = {}, list(state["errors"])
    for tgt in TARGETS:
        mdl = bundle["models"][tgt]
        try:
            out[tgt] = mdl.predict(frame, rows)
            families[tgt] = mdl.family
        except Exception as exc:  # model failure -> persistence fallback, recorded
            errors.append(f"forecast {tgt} failed ({exc}); naive fallback")
            out[tgt] = frame[tgt].to_numpy(dtype=float)[rows]
            families[tgt] = "naive_fallback"
    out["wind_direction"] = (np.degrees(np.arctan2(out["wind_dir_sin"], out["wind_dir_cos"])) + 360) % 360
    families["wind_direction"] = families["wind_dir_sin"]

    ledger = out.reset_index().melt(id_vars="forecast_time", var_name="target", value_name="value")
    ledger["run_id"], ledger["run_time"] = state["run_id"], state["run_time"]
    ledger["model_family"] = ledger["target"].map(families)
    ledger["model_version"] = int(state["model_version"] or -1)
    ledger["issued_from"] = frame.index[-1]
    ledger["horizon_h"] = ((ledger["forecast_time"] - frame.index[-1]) / pd.Timedelta(hours=1)).astype(int)
    get_store().insert(FG["ledger"], ledger, ["run_id", "target", "forecast_time"], "run_time",
                       "Forecast Ledger: every 24h forecast issued by the Forecast Agent")
    log.info("Forecast Agent: %d forecasts for %s .. %s", len(ledger), out.index.min(), out.index.max())
    return {"forecast": out, "errors": errors}


ALERT_SYSTEM = ("You are a public-safety weather alert writer. Write short, calm, specific alerts. "
                "Never invent numbers beyond those given. Respond only with JSON.")


def alert_agent(state: WeatherState) -> dict:
    """Fixed rules decide WHETHER there is an alert; the LLM only words it for three audiences."""
    fc = state.get("forecast")
    if fc is None or fc.empty:
        return {}
    alerts = evaluate_rules(fc, state["run_id"])
    seen = set(state["previous"].get("active_alert_ids", []))
    new = [a for a in alerts if a["alert_id"] not in seen]
    agent_log: AgentLog = state["agent_log"]
    if new:
        payload = [{"alert_id": a["alert_id"], "hazard": a["hazard"], "level": a["level"], "metric": a["metric"],
                    "peak_value": a["peak_value"], "threshold": a["threshold"],
                    "window_local_time": f"{local_time(a['start_time']):%a %d %b %H:%M} to {local_time(a['end_time']):%a %d %b %H:%M}"} for a in new]
        prompt = (f"City: {CITY.name}. Hazard alerts from fixed forecast rules:\n{json.dumps(payload, indent=1)}\n\n"
                  "For EACH alert_id return an object with keys general_public, sensitive_groups, outdoor_workers "
                  "(1-2 sentences each, include the level, hazard, time window and one concrete action). "
                  'Format: {"alerts": {"<alert_id>": {"general_public": "...", "sensitive_groups": "...", "outdoor_workers": "..."}}}')

        def validate(text):
            data = parse_json(["alerts"])(text)["alerts"]
            for a in new:
                msg = data[a["alert_id"]]
                for k in ("general_public", "sensitive_groups", "outdoor_workers"):
                    if not isinstance(msg[k], str) or len(msg[k]) < 10:
                        raise ValueError(f"bad message {k}")
            return data

        msgs, model = call_llm(agent_log, "alert_agent", ALERT_SYSTEM, prompt, json_mode=True, validate=validate)
        for a in new:
            if msgs:
                a.update(msgs[a["alert_id"]], message_source=f"llm:{model}")
            else:
                a.update(template_messages(a, CITY.name), message_source="template_fallback")
    # alerts that persist from earlier runs keep their earlier wording
    prev = get_store().read(FG["alerts"], start=state["run_time"] - timedelta(hours=48), event_time="created_at")
    for a in alerts:
        if a in new:
            continue
        old = prev[prev["alert_id"] == a["alert_id"]] if not prev.empty else pd.DataFrame()
        if not old.empty:
            o = old.sort_values("created_at").iloc[-1]
            a.update({k: o[k] for k in ("general_public", "sensitive_groups", "outdoor_workers", "message_source")})
        else:
            a.update(template_messages(a, CITY.name), message_source="template_fallback")
    for a in alerts:
        a["created_at"], a["is_new"] = state["run_time"], int(a in new)
    if alerts:
        get_store().insert(FG["alerts"], pd.DataFrame(alerts), ["alert_id", "run_id"], "created_at",
                           "Hazard alerts for the general public, sensitive groups and outdoor workers")
    log.info("Alert Agent: %d active alerts, %d new", len(alerts), len(new))
    return {"alerts": alerts, "new_alerts": new}


def route_after_alerts(state: WeatherState) -> str:
    if state.get("forecast") is None or state["forecast"].empty:
        return "drift_agent"
    last = state["previous"].get("last_report_time")
    stale = last is None or pd.isna(last) or (state["run_time"] - pd.Timestamp(last)) >= timedelta(hours=24)
    return "report_agent" if (stale or state["new_alerts"] or state.get("force_report")) else "drift_agent"


REPORT_SYSTEM = ("You are a newspaper weather correspondent. Write accurate, engaging, plain-language "
                 "reports using only the data provided. Respond only with JSON.")


def _summary(fc: pd.DataFrame, tz: str) -> dict:
    loc = fc.copy()
    loc.index = loc.index.tz_localize("UTC").tz_convert(tz)
    def peak(col, fn="max"):
        t = getattr(loc[col], f"idx{fn}")()
        return {"value": round(float(loc[col].loc[t]), 1), "time": f"{t:%a %H:%M}"}
    return {
        "aqi": {**peak("aqi"), "category": aqi_category(float(loc["aqi"].max())), "mean": round(float(loc["aqi"].mean()))},
        "temperature_c": {"max": peak("temperature"), "min": peak("temperature", "min")},
        "precipitation_mm_total": round(float(loc["precipitation"].sum()), 1),
        "rain_probability_max": {**peak("rain")},
        "humidity_pct": {"max": peak("humidity"), "min": peak("humidity", "min")},
        "uv_index": peak("uv_index"),
        "wind": {"max_speed_ms": peak("wind_speed"),
                 "mean_direction_deg": round(float(np.degrees(np.arctan2(loc["wind_dir_sin"].mean(),
                                                                         loc["wind_dir_cos"].mean())) % 360))},
        "period_local": f"{loc.index.min():%a %d %b %H:%M} - {loc.index.max():%a %d %b %H:%M} ({tz})",
    }


def _compass(deg: float) -> str:
    return ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"][int((deg + 22.5) % 360 // 45)]


def template_report(s: dict, alerts: list[dict]) -> dict:
    t, w = s["temperature_c"], s["wind"]
    headline = (f"{CITY.name}: {alerts[0]['hazard']} {alerts[0]['level']} in effect" if alerts
                else f"{CITY.name}: highs near {t['max']['value']}°C, air quality {s['aqi']['category'].lower()}")
    rain = (f"Rain is likely, with up to {s['precipitation_mm_total']} mm expected"
            if s["rain_probability_max"]["value"] >= 0.5 else
            f"Rain chances stay low (peak {s['rain_probability_max']['value']:.0%})")
    body = (f"{CITY.name} can expect temperatures between {t['min']['value']}°C ({t['min']['time']}) and "
            f"{t['max']['value']}°C ({t['max']['time']}) over the next 24 hours. {rain}. "
            f"Humidity ranges from {s['humidity_pct']['min']['value']}% to {s['humidity_pct']['max']['value']}%, "
            f"and the UV index peaks at {s['uv_index']['value']} around {s['uv_index']['time']}. "
            f"Winds from the {_compass(w['mean_direction_deg'])} reach {w['max_speed_ms']['value']} m/s. "
            f"Air quality is forecast to peak at AQI {s['aqi']['value']} ({s['aqi']['category']}) around {s['aqi']['time']}.")
    if alerts:
        body += " Active alerts: " + "; ".join(f"{a['level']} - {a['hazard']}" for a in alerts) + "."
    return {"headline": headline, "body": body}


def report_agent(state: WeatherState) -> dict:
    s = _summary(state["forecast"], CITY.timezone)
    alerts = state["alerts"]
    prompt = (f"City: {CITY.name}. 24-hour forecast summary (local time):\n{json.dumps(s, indent=1)}\n"
              f"Active alerts: {json.dumps([{k: a[k] for k in ('hazard', 'level', 'peak_value')} for a in alerts])}\n\n"
              "Write a news-style weather report: a headline (max 12 words) and a body of 3 short paragraphs "
              "(overall picture; air quality and health; what to plan for). Mention every alert. "
              'Return {"headline": "...", "body": "..."}')

    def validate(text):
        d = parse_json(["headline", "body"])(text)
        if len(d["body"]) < 80:
            raise ValueError("report too short")
        return d

    out, model = call_llm(state["agent_log"], "report_agent", REPORT_SYSTEM, prompt, json_mode=True,
                          validate=validate, temperature=0.6)
    source = f"llm:{model}" if out else "template_fallback"
    out = out or template_report(s, alerts)
    trigger = "new_alert" if state["new_alerts"] else ("manual" if state.get("force_report") else "daily")
    report = {"report_id": uuid.uuid4().hex, "run_id": state["run_id"], "created_at": state["run_time"],
              "headline": out["headline"], "body": out["body"], "source": source, "trigger": trigger,
              "n_alerts": len(alerts), "summary_json": json.dumps(s)}
    get_store().insert(FG["reports"], pd.DataFrame([report]), ["report_id"], "created_at", "News-style weather reports")
    log.info("Report Agent: %s (%s)", report["headline"], source)
    return {"report": report}


def _trigger_retrain(reason: str) -> str:
    if KEYS.github_token and KEYS.github_repo:
        import os
        url = f"https://api.github.com/repos/{KEYS.github_repo}/actions/workflows/{TRAIN_WORKFLOW_FILE}/dispatches"
        try:
            r = requests.post(url, timeout=20, json={"ref": os.getenv("GITHUB_REF_NAME", "main"), "inputs": {"reason": reason}},
                              headers={"Authorization": f"Bearer {KEYS.github_token}", "Accept": "application/vnd.github+json"})
        except requests.RequestException as exc:  # never lose the run's logs over a failed dispatch
            return f"retrain_dispatch_failed_{type(exc).__name__}"
        return "retrain_dispatched" if r.status_code == 204 else f"retrain_dispatch_failed_{r.status_code}"
    return "retrain_requested_no_github_token"


def _notify_team(text: str) -> str:
    if not KEYS.team_webhook:
        return "team_notified_via_drift_log"
    try:
        r = requests.post(KEYS.team_webhook, json={"text": text, "content": text}, timeout=15)
        return "team_notified_webhook" if r.status_code < 300 else f"team_webhook_failed_{r.status_code}"
    except Exception as exc:
        return f"team_webhook_failed_{type(exc).__name__}"


def drift_agent(state: WeatherState) -> dict:
    """Data drift (PSI live vs training) + model drift (recent ledger error vs validation RMSE)."""
    bundle, feats, now = state["bundle"], state["features"], state["run_time"]
    if bundle is None or feats.empty:
        return {}
    events = []
    live = feats[feats["timestamp"] > now - timedelta(hours=DRIFT_WINDOW_HOURS)]
    seasonal = seasonal_reference(bundle.get("reference_data"), pd.DatetimeIndex(live["timestamp"]))
    reference, ref_kind = (seasonal, "seasonal") if seasonal else (bundle["reference"], "full_train")
    for col, ref in reference.items():
        score = psi(ref, live[col].to_numpy()) if col in live else np.nan
        if np.isnan(score):
            continue
        thr = bundle.get("psi_thresholds", {}).get(col, DATA_DRIFT_PSI_THRESHOLD)
        events.append({"drift_type": "data", "metric": col, "score": round(score, 4),
                       "threshold": round(thr, 4), "detected": int(score > thr),
                       "details": json.dumps({"live_mean": float(live[col].mean()), "train_mean": ref["mean"],
                                              "window_h": DRIFT_WINDOW_HOURS, "n": int(len(live)),
                                              "reference": ref_kind})})
    ledger = get_store().read(FG["ledger"], start=now - timedelta(hours=MODEL_DRIFT_WINDOW_HOURS + 48), event_time="run_time")
    errs = recent_errors(ledger, feats, MODEL_DRIFT_WINDOW_HOURS, now)
    for tgt, g in errs.groupby("target"):
        if tgt not in bundle["val_metrics"] or len(g) < 12:
            continue
        rmse = float(np.sqrt(np.mean(g["error"] ** 2)))
        base = bundle["val_metrics"][tgt]["rmse"]
        ratio = rmse / base if base > 0 else np.nan
        events.append({"drift_type": "model", "metric": tgt, "score": round(ratio, 4),
                       "threshold": MODEL_DRIFT_RATIO_THRESHOLD, "detected": int(ratio > MODEL_DRIFT_RATIO_THRESHOLD),
                       "details": json.dumps({"live_rmse": rmse, "val_rmse": base, "n": int(len(g)),
                                              "window_h": MODEL_DRIFT_WINDOW_HOURS})})

    detected = [e for e in events if e["detected"]]
    action, retrain = "none", False
    if detected:
        last = state["previous"].get("last_retrain_trigger")
        cooled = last is None or pd.isna(last) or (now - pd.Timestamp(last)) >= timedelta(hours=RETRAIN_COOLDOWN_HOURS)
        names = ", ".join(f"{e['drift_type']}:{e['metric']}={e['score']}" for e in detected)
        note = _notify_team(f"[AgentWeather {CITY.name}] drift detected: {names}")
        if cooled:
            outcome = _trigger_retrain("drift")
            # a failed dispatch must not start the cooldown, so the next hourly run tries again
            action, retrain = f"{outcome};{note}", "failed" not in outcome
        else:
            action = f"retrain_cooldown_active;{note}"
    for e in events:
        e.update(event_id=f"{state['run_id']}|{e['drift_type']}|{e['metric']}", run_id=state["run_id"],
                 timestamp=now, action_taken=action if e["detected"] else "none")
    if events:
        get_store().insert(FG["drift"], pd.DataFrame(events), ["event_id"], "timestamp",
                           "Drift checks: data (PSI) and model (live/val RMSE ratio)")
    log.info("Drift Agent: %d checks, %d drifted, action=%s", len(events), len(detected), action)
    return {"drift_events": events, "retrain_triggered": retrain}


def persist(state: WeatherState) -> dict:
    store, prev, now = get_store(), state["previous"], state["run_time"]
    agent_log: AgentLog = state["agent_log"]
    if agent_log.calls:
        store.insert(FG["calls"], pd.DataFrame(agent_log.calls), ["call_id"], "timestamp", "Every LLM call by every agent")
    if agent_log.failures:
        store.insert(FG["failures"], pd.DataFrame(agent_log.failures), ["call_id"], "timestamp", "Failed LLM calls")
    report = state.get("report")
    row = {
        "run_id": state["run_id"], "run_time": now, "model_version": int(state.get("model_version") or -1),
        "n_forecasts": int(0 if state.get("forecast") is None else state["forecast"].size),
        "active_alert_ids": json.dumps([a["alert_id"] for a in state.get("alerts", [])]),
        "max_alert_level": max([LEVELS[a["level"]] for a in state.get("alerts", [])], default=0),
        "new_alerts": len(state.get("new_alerts", [])),
        "report_id": report["report_id"] if report else "",
        "last_report_time": now if report else prev.get("last_report_time", pd.NaT),
        "drift_detected": int(any(e["detected"] for e in state.get("drift_events", []))),
        "last_retrain_trigger": now if state.get("retrain_triggered") else prev.get("last_retrain_trigger", pd.NaT),
        "llm_calls": len(agent_log.calls), "llm_failures": len(agent_log.failures),
        "errors": json.dumps(state.get("errors", [])),
    }
    df = pd.DataFrame([row])
    for c in ("last_report_time", "last_retrain_trigger"):
        df[c] = pd.to_datetime(df[c])
    store.insert(FG["ledger_runs"], df, ["run_id"], "run_time", "Forecast Ledger run state shared between agent runs")
    return {}


def build_graph():
    g = StateGraph(WeatherState)
    for name, fn in [("load_context", load_context), ("forecast_agent", forecast_agent), ("alert_agent", alert_agent),
                     ("report_agent", report_agent), ("drift_agent", drift_agent), ("persist", persist)]:
        g.add_node(name, fn)
    g.add_edge(START, "load_context")
    g.add_edge("load_context", "forecast_agent")
    g.add_edge("forecast_agent", "alert_agent")
    g.add_conditional_edges("alert_agent", route_after_alerts, {"report_agent": "report_agent", "drift_agent": "drift_agent"})
    g.add_edge("report_agent", "drift_agent")
    g.add_edge("drift_agent", "persist")
    g.add_edge("persist", END)
    return g.compile()


def run_graph(force_report: bool = False, run_time: pd.Timestamp | None = None) -> dict:
    run_id = f"agents_{_now():%Y%m%d%H%M%S}_{uuid.uuid4().hex[:6]}"
    state = build_graph().invoke({"run_id": run_id, "force_report": force_report, "run_time": run_time,
                                  "agent_log": AgentLog(run_id)})
    return {"run_id": run_id, "alerts": len(state.get("alerts", [])), "new_alerts": len(state.get("new_alerts", [])),
            "report": (state.get("report") or {}).get("headline"), "drift_detected": sum(e["detected"] for e in state.get("drift_events", [])),
            "retrain_triggered": state.get("retrain_triggered"), "errors": state.get("errors"),
            "llm_calls": len(state["agent_log"].calls), "llm_failures": len(state["agent_log"].failures)}
