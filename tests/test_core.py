"""Offline tests: no API keys, no network, local store in a temp dir."""
import json

import numpy as np
import pandas as pd
import pytest

from agentweather import alerts as A
from agentweather.aqi import aqi_category, us_aqi
from agentweather.config import TARGETS
from agentweather.drift import psi, reference_bins
from agentweather.features import build_features, fuse, impute, raw_long
from agentweather.llm import AgentLog, call_llm
from agentweather.store import LocalStore


def synthetic_obs(days=60, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=days * 24, freq="h", name="timestamp")
    h = idx.hour.to_numpy()
    temp = 22 + 6 * np.sin(2 * np.pi * (h - 9) / 24) + rng.normal(0, 0.5, len(idx))
    pm25 = np.clip(35 + 15 * np.sin(2 * np.pi * (h - 20) / 24) + rng.normal(0, 5, len(idx)), 1, None)
    deg = (250 + 40 * np.sin(2 * np.pi * h / 24)) % 360
    return pd.DataFrame({
        "temperature": temp, "humidity": np.clip(60 - 1.5 * (temp - 22) + rng.normal(0, 3, len(idx)), 5, 100),
        "precipitation": np.where(rng.random(len(idx)) < 0.05, rng.gamma(1, 2, len(idx)), 0.0),
        "wind_speed": np.clip(3 + 2 * np.sin(2 * np.pi * (h - 14) / 24) + rng.normal(0, 0.5, len(idx)), 0, None),
        "wind_dir_sin": np.sin(np.radians(deg)), "wind_dir_cos": np.cos(np.radians(deg)),
        "pressure": 1012 + rng.normal(0, 1, len(idx)), "cloud_cover": rng.uniform(0, 100, len(idx)),
        "pm2_5": pm25, "pm10": pm25 * 2.2, "uv_index": np.clip(8 * np.sin(np.pi * (h - 6) / 12), 0, None),
    }, index=idx)


def test_aqi_breakpoints():
    assert us_aqi([9.0], [0])[0] == pytest.approx(50)
    assert us_aqi([35.4], [0])[0] == pytest.approx(100)
    assert us_aqi([np.nan], [154])[0] == pytest.approx(100)  # PM10 fallback
    assert aqi_category(160) == "Unhealthy"


def test_fusion_priority_and_average():
    t = pd.DatetimeIndex(["2026-01-01 00:00"], name="timestamp")
    raw = raw_long({
        "open_meteo": pd.DataFrame({"temperature": [20.0]}, index=t),
        "openweather": pd.DataFrame({"temperature": [25.0]}, index=t),
        "openweather_air": pd.DataFrame({"pm2_5": [10.0], "pm10": [20.0]}, index=t),
        "open_meteo_air": pd.DataFrame({"pm2_5": [30.0], "pm10": [40.0], "uv_index": [3.0]}, index=t),
    })
    obs = fuse(raw)
    assert obs["temperature"].iloc[0] == 20.0          # Open-Meteo has priority
    assert obs["pm2_5"].iloc[0] == 20.0                # PM is averaged
    assert obs["aqi"].iloc[0] == pytest.approx(us_aqi([20.0], [30.0])[0])


def test_imputation_short_and_long_gaps():
    obs = synthetic_obs(5)[["temperature", "humidity", "precipitation", "wind_speed", "wind_dir_sin",
                            "wind_dir_cos", "pressure", "cloud_cover", "pm2_5", "pm10", "uv_index"]].copy()
    obs["aqi"], obs["rain"] = us_aqi(obs["pm2_5"], obs["pm10"]), 0.0
    truth = obs["temperature"].copy()
    obs.iloc[30:32, obs.columns.get_loc("temperature")] = np.nan      # 2h gap -> interpolation
    obs.iloc[60:70, obs.columns.get_loc("temperature")] = np.nan      # 10h gap -> seasonal naive
    out = impute(obs.drop(obs.index[50]))                              # missing row -> reindexed
    assert len(out) == len(obs) and not out.isna().any().any()
    assert out["imp_temperature"].sum() == 13
    assert out["temperature"].iloc[65] == pytest.approx(truth.iloc[41], abs=1e-9)  # value 24h earlier


def test_targets_are_shifted_24h():
    obs = synthetic_obs(5)
    obs["aqi"], obs["rain"] = us_aqi(obs["pm2_5"], obs["pm10"]), (obs["precipitation"] >= 0.1).astype(float)
    f = build_features(impute(obs))
    assert f["target_temperature"].iloc[10] == f["temperature"].iloc[34]
    assert f[[f"target_{t}" for t in TARGETS]].iloc[-24:].isna().all().all()   # newest 24h: no target
    assert f["target_temperature"].iloc[:-24].notna().all()


def test_alert_rules_pick_highest_level():
    idx = pd.date_range("2026-06-01", periods=24, freq="h")
    fc = pd.DataFrame({"aqi": np.r_[np.full(12, 90), np.full(12, 170)], "temperature": 30, "precipitation": 0,
                       "rain": 0.1, "humidity": 50, "uv_index": 11.5, "wind_speed": 3}, index=idx)
    alerts = {a["metric"]: a for a in A.evaluate_rules(fc, "r1")}
    assert alerts["aqi"]["level"] == "warning" and alerts["aqi"]["hours_affected"] == 12
    assert alerts["uv_index"]["level"] == "danger"
    assert "temperature" not in alerts
    msgs = A.template_messages(alerts["aqi"], "Testville")
    assert set(msgs) == {"general_public", "sensitive_groups", "outdoor_workers"}


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    ref = reference_bins(pd.DataFrame({"aqi": rng.normal(100, 10, 5000)}), cols=["aqi"])["aqi"]
    assert psi(ref, rng.normal(100, 10, 500)) < 0.05
    assert psi(ref, rng.normal(140, 10, 500)) > 0.25


def test_llm_without_key_falls_back_and_logs(monkeypatch):
    import agentweather.llm as L
    monkeypatch.setattr(L, "KEYS", type("K", (), {"groq": None})())
    log = AgentLog("run")
    out, model = call_llm(log, "alert_agent", "sys", "prompt")
    assert out is None and model is None
    assert log.calls[0]["status"] == "skipped_no_key" and len(log.failures) == 1


def test_llm_invalid_json_moves_to_next_model(monkeypatch):
    import agentweather.llm as L
    monkeypatch.setattr(L, "KEYS", type("K", (), {"groq": "x"})())
    monkeypatch.setattr(L, "LLM_MODELS", ["m1", "m2"])
    replies = iter(["not json", json.dumps({"headline": "h", "body": "b"})])
    monkeypatch.setattr(L, "_post", lambda *a, **k: next(replies))
    log = AgentLog("run")
    out, model = call_llm(log, "report_agent", "s", "p", validate=L.parse_json(["headline", "body"]))
    assert model == "m2" and out["headline"] == "h"
    assert [c["status"] for c in log.calls] == ["invalid_response", "success"]


def test_end_to_end_local(tmp_path, monkeypatch):
    """Features -> training (fast families) -> agent graph, all on a temp local store."""
    import agentweather.agents.graph as G
    import agentweather.store as S
    from agentweather import training_pipeline as T
    from agentweather.config import FG

    store = LocalStore(tmp_path)
    monkeypatch.setattr(S, "get_store", lambda: store)
    monkeypatch.setattr(G, "get_store", lambda: store)
    import agentweather.llm as L
    monkeypatch.setattr(L, "KEYS", type("K", (), {"groq": None})())
    monkeypatch.setattr(G, "KEYS", type("K", (), {"github_token": None, "github_repo": None, "team_webhook": None})())

    obs = synthetic_obs(60)
    obs["aqi"], obs["rain"] = us_aqi(obs["pm2_5"], obs["pm10"]), (obs["precipitation"] >= 0.1).astype(float)
    feats = build_features(impute(obs)).reset_index()
    store.insert(FG["features"], feats, ["timestamp"], "timestamp")

    res = T.run("test", families=["naive", "ridge", "sarimax"], store=store)
    assert res["registered"] and res["version"] == 1
    res2 = T.run("test", families=["naive"], store=store)   # naive cannot beat ridge -> no new version
    assert not res2["registered"]

    out = G.run_graph(run_time=feats["timestamp"].max())
    assert out["errors"] == []
    ledger = store.read(FG["ledger"], event_time="run_time")
    assert len(ledger) == 24 * (len(TARGETS) + 1)
    assert store.read(FG["reports"], event_time="created_at")["source"].iloc[0] == "template_fallback"
    assert not store.read(FG["failures"]).empty           # missing key is logged as a failure
    assert not store.read(FG["drift"]).empty
    runs = store.read(FG["ledger_runs"], event_time="run_time")
    assert len(runs) == 1

    out2 = G.run_graph(run_time=feats["timestamp"].max())   # second run reads ledger state: no new report
    assert out2["report"] is None


def test_failed_retrain_dispatch_does_not_start_cooldown(monkeypatch):
    import requests

    import agentweather.agents.graph as G
    monkeypatch.setattr(G, "KEYS", type("K", (), {"github_token": "t", "github_repo": "o/r", "team_webhook": None})())
    monkeypatch.setattr(G, "get_store", lambda: type("S", (), {
        "read": lambda *a, **k: pd.DataFrame(), "insert": lambda *a, **k: None})())
    rng = np.random.default_rng(0)
    now = pd.Timestamp("2026-06-08")
    feats = pd.DataFrame({"timestamp": pd.date_range(end=now, periods=168, freq="h"), "aqi": rng.normal(200, 10, 168)})
    ref = reference_bins(pd.DataFrame({"aqi": rng.normal(100, 10, 2000)}), cols=["aqi"])
    state = {"run_id": "r", "run_time": now, "features": feats, "previous": {},
             "bundle": {"reference": ref, "val_metrics": {}}}

    def offline(*a, **k):
        raise requests.ConnectionError("offline")
    monkeypatch.setattr(G.requests, "post", offline)
    out = G.drift_agent(state)
    assert out["drift_events"][0]["detected"] == 1 and out["retrain_triggered"] is False
    assert "retrain_dispatch_failed" in out["drift_events"][0]["action_taken"]

    monkeypatch.setattr(G.requests, "post", lambda *a, **k: type("R", (), {"status_code": 204})())
    assert G.drift_agent(state)["retrain_triggered"] is True


def test_alert_times_are_local():
    assert A.local_time(pd.Timestamp("2026-06-01 02:00"), "Asia/Karachi").hour == 7  # UTC+5


def test_aqicn_rejects_far_and_stale_stations(monkeypatch):
    import agentweather.sources as S
    now = pd.Timestamp.now(tz="UTC").floor("h")
    monkeypatch.setattr(S, "KEYS", type("K", (), {"aqicn": "x"})())

    def feed(geo, when):
        return lambda *a, **k: {"status": "ok", "data": {"aqi": 120, "city": {"name": "s", "geo": geo},
                                                         "time": {"iso": when.isoformat()}}}
    near = [S.CITY.lat, S.CITY.lon + 0.05]
    monkeypatch.setattr(S, "_get", feed(near, now))
    assert S.aqicn_current()["aqi"].iloc[0] == 120
    monkeypatch.setattr(S, "_get", feed([28.56, 77.19], now))                       # Delhi
    assert S.aqicn_current().empty
    monkeypatch.setattr(S, "_get", feed(near, now - pd.Timedelta(days=30)))         # offline station
    assert S.aqicn_current().empty


def test_store_retries_only_transient_faults(monkeypatch):
    import agentweather.store as S
    monkeypatch.setattr(S.time, "sleep", lambda s: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("Generic HdfsObjectStore error")
        return "saved"
    assert S.with_retry(flaky, "insert") == "saved" and len(calls) == 3

    def always(exc, seen):
        seen.append(1)
        raise exc
    seen = []
    with pytest.raises(OSError):                       # a lasting outage still fails loudly
        S.with_retry(lambda: always(OSError("down"), seen), "insert")
    assert len(seen) == 4
    seen = []
    with pytest.raises(ValueError):                    # real bugs are not retried
        S.with_retry(lambda: always(ValueError("bad schema"), seen), "insert")
    assert len(seen) == 1


def test_openweather_history_keeps_recent_data_when_old_data_fails(monkeypatch):
    import agentweather.sources as S
    end = pd.Timestamp("2026-06-30")
    calls = []

    def fake(url, params, **k):
        calls.append(params)
        if params["start"] < (end - pd.Timedelta(days=6)).timestamp():
            return None                                      # older than 6 days: service times out
        return {"list": [{"dt": h, "main": {"aqi": 2}, "components": {"pm2_5": 10.0, "pm10": 40.0}}
                         for h in range(params["start"], params["end"], 3600)]}
    monkeypatch.setattr(S, "KEYS", type("K", (), {"openweather": "x"})())
    monkeypatch.setattr(S, "_get", fake)
    monkeypatch.setattr(S.time, "sleep", lambda s: None)
    df = S.openweather_air_history((end - pd.Timedelta(days=365)).to_pydatetime(), end.to_pydatetime())
    assert len(df) == 6 * 24 and df.index.is_unique
    assert len(calls) == 4                                   # 2 good chunks, then gives up after 2 failures


def test_hopsworks_read_does_not_hide_an_outage(monkeypatch):
    import agentweather.store as S
    monkeypatch.setattr(S.time, "sleep", lambda s: None)
    FlightTimedOutError = type("FlightTimedOutError", (Exception,), {})

    def store_failing_with(cause):
        def read(**k):
            raise RuntimeError("Could not read data using Hopsworks Query Service.") from cause
        st = S.HopsworksStore.__new__(S.HopsworksStore)
        st._fgs = {"t": type("FG", (), {"read": staticmethod(read)})()}
        return st
    with pytest.raises(RuntimeError):
        store_failing_with(FlightTimedOutError("Deadline Exceeded")).read("t")
    assert store_failing_with(ValueError("no data yet")).read("t").empty
