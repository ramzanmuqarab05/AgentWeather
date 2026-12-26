"""Training pipeline (daily, and on demand when the Drift Agent requests it).

    python -m agentweather.training_pipeline --reason schedule|drift|manual

1. Read features + targets from the Feature Store.
2. Time-based split: train | 24h purge gap | validation (newest VAL_FRACTION of labelled rows).
   The purge gap stops training targets from overlapping the validation period.
3. For every target fit naive, Ridge, Random Forest, LSTM and SARIMAX; score RMSE, MAE, R².
4. Champion/challenger per target: the current registered model is re-scored on the SAME new
   validation window; it is replaced only if the best new candidate has a lower RMSE.
5. Register a new bundle version only when at least one target improved.
6. SHAP explanations (Random Forest, TreeExplainer) + all metrics -> Feature Store for the dashboard.
"""
from __future__ import annotations

import argparse
import json
import logging
import tempfile
import time
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import models as M
from .config import FG, HORIZON, MODEL_NAME, TARGETS, VAL_FRACTION
from .config import DATA_DRIFT_PSI_THRESHOLD
from .drift import MONITORED, calibrate_psi_thresholds, reference_bins
from .features import feature_columns
from .store import get_store

log = logging.getLogger("training_pipeline")


def load_frame(store) -> pd.DataFrame:
    df = store.read(FG["features"])
    if df.empty:
        raise RuntimeError("Feature group is empty - run the backfill first")
    df = df.drop(columns=[c for c in ["ingested_at"] if c in df]).sort_values("timestamp")
    df = df.drop_duplicates("timestamp", keep="last").set_index("timestamp")
    grid = pd.date_range(df.index.min(), df.index.max(), freq="h", name="timestamp")
    if len(grid) != len(df):  # missed hourly runs: keep positions contiguous for LSTM/SARIMAX
        log.warning("Filling %d missing hourly rows", len(grid) - len(df))
        targets = [c for c in df if c.startswith("target_")]
        df = df.reindex(grid)
        feat = [c for c in df if c not in targets]
        df[feat] = df[feat].interpolate(limit_direction="both")
    return df


def split(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    labelled = np.where(frame[[f"target_{t}" for t in TARGETS]].notna().all(axis=1).to_numpy())[0]
    n_val = max(int(len(labelled) * VAL_FRACTION), 48)
    val = labelled[-n_val:]
    train = labelled[labelled < val[0] - HORIZON]  # purge gap
    return train, val


def scores(y, p) -> dict:
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))), "mae": float(mean_absolute_error(y, p)),
            "r2": float(r2_score(y, p))}


def angle_scores(s_true, c_true, s_pred, c_pred) -> dict:
    """Wind direction in degrees from sin/cos components (circular error)."""
    a_true = np.degrees(np.arctan2(s_true, c_true))
    a_pred = np.degrees(np.arctan2(s_pred, c_pred))
    err = (a_pred - a_true + 180) % 360 - 180
    r2 = (r2_score(s_true, s_pred) + r2_score(c_true, c_pred)) / 2
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))), "r2": float(r2)}


def shap_tables(model: M.SklearnForecaster, frame, rows, run_id, target, n=250):
    import shap
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(rows, size=min(n, len(rows)), replace=False))
    X = frame[model.feature_cols].iloc[rows]
    sv = shap.TreeExplainer(model.model).shap_values(X)
    imp = pd.DataFrame({"feature": model.feature_cols, "mean_abs_shap": np.abs(sv).mean(0)})
    imp = imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp["rank"] = np.arange(1, len(imp) + 1)
    imp["run_id"], imp["target"] = run_id, target
    top = imp["feature"].head(8).tolist()
    samples = []
    for f in top:
        j = model.feature_cols.index(f)
        samples.append(pd.DataFrame({"run_id": run_id, "target": target, "feature": f,
                                     "sample": np.arange(len(rows)), "shap_value": sv[:, j],
                                     "feature_value": X[f].to_numpy(dtype=float)}))
    return imp.head(20), pd.concat(samples, ignore_index=True)


def run(reason: str = "schedule", families=None, store=None) -> dict:
    t0 = time.time()
    store = store or get_store()
    families = families or M.FAMILIES
    run_id = f"train_{pd.Timestamp.now(tz='UTC'):%Y%m%d%H%M%S}_{uuid.uuid4().hex[:6]}"
    frame = load_frame(store)
    feat_cols = feature_columns(frame)
    train, val = split(frame)
    log.info("run %s: %d train rows, %d val rows, %d features", run_id, len(train), len(val), len(feat_cols))
    if len(train) < 24 * 14:
        raise RuntimeError("Need at least 14 days of labelled training data")

    champion = store.latest_model()
    champ_bundle = joblib.load(Path(champion[0]) / "bundle.joblib") if champion else None
    rows, preds, new_models = [], {}, {}
    for tgt in TARGETS:
        y_val = frame[f"target_{tgt}"].to_numpy(dtype=float)[val]
        cands = {}
        for fam in families:
            ts = time.time()
            try:
                mdl = M.make(fam, tgt, feat_cols).fit(frame, train)
                p = mdl.predict(frame, val)
            except Exception as exc:
                log.exception("%s/%s failed: %s", tgt, fam, exc)
                continue
            cands[fam] = mdl
            preds[(tgt, fam)] = p
            rows.append({"target": tgt, "model": fam, **scores(y_val, p), "fit_seconds": time.time() - ts})
            log.info("%-13s %-14s rmse=%.3f", tgt, fam, rows[-1]["rmse"])
        best_fam = min(cands, key=lambda f: next(r["rmse"] for r in rows if r["target"] == tgt and r["model"] == f))
        new_models[tgt] = cands[best_fam]

    metrics = pd.DataFrame(rows)
    # wind direction as an angle, per family that produced both components
    for fam in families:
        if ("wind_dir_sin", fam) in preds and ("wind_dir_cos", fam) in preds:
            s = frame["target_wind_dir_sin"].to_numpy(dtype=float)[val]
            c = frame["target_wind_dir_cos"].to_numpy(dtype=float)[val]
            metrics.loc[len(metrics)] = {"target": "wind_direction", "model": fam, **angle_scores(
                s, c, preds[("wind_dir_sin", fam)], preds[("wind_dir_cos", fam)]), "fit_seconds": 0.0}

    # ---- champion / challenger on the same validation window
    final_models, decisions, improved = {}, {}, False
    for tgt in TARGETS:
        y_val = frame[f"target_{tgt}"].to_numpy(dtype=float)[val]
        chal = new_models[tgt]
        chal_rmse = float(metrics.query("target == @tgt and model == @chal.family")["rmse"].iloc[0])
        champ_rmse = np.inf
        if champ_bundle and tgt in champ_bundle["models"]:
            try:
                champ_rmse = scores(y_val, champ_bundle["models"][tgt].predict(frame, val))["rmse"]
            except Exception as exc:
                log.warning("champion %s could not be re-scored: %s", tgt, exc)
        if chal_rmse < champ_rmse:
            final_models[tgt], improved = chal, True
            decisions[tgt] = {"selected": chal.family, "source": "new", "val_rmse": chal_rmse,
                              "champion_rmse": None if np.isinf(champ_rmse) else champ_rmse}
        else:
            final_models[tgt] = champ_bundle["models"][tgt]
            decisions[tgt] = {"selected": final_models[tgt].family, "source": "champion",
                              "val_rmse": champ_rmse, "challenger_rmse": chal_rmse}
        log.info("%s -> %s", tgt, decisions[tgt])

    val_metrics = {}
    for tgt in TARGETS:
        y_val = frame[f"target_{tgt}"].to_numpy(dtype=float)[val]
        val_metrics[tgt] = scores(y_val, final_models[tgt].predict(frame, val))

    version = champion[1].get("version") if champion else None
    if improved:
        bundle = {
            "models": final_models, "feature_cols": feat_cols, "val_metrics": val_metrics,
            "decisions": decisions, "reference": reference_bins(frame.iloc[train]),
            "reference_data": frame.iloc[train][MONITORED].astype("float32"),
            "psi_thresholds": calibrate_psi_thresholds(frame.iloc[train][MONITORED], DATA_DRIFT_PSI_THRESHOLD),
            "trained_at": str(pd.Timestamp.now(tz="UTC")), "run_id": run_id, "reason": reason,
            "train_range": [str(frame.index[train[0]]), str(frame.index[train[-1]])],
            "val_range": [str(frame.index[val[0]]), str(frame.index[val[-1]])],
        }
        with tempfile.TemporaryDirectory() as d:
            joblib.dump(bundle, Path(d) / "bundle.joblib", compress=3)
            (Path(d) / "metrics.json").write_text(json.dumps({"val_metrics": val_metrics, "decisions": decisions}, indent=2))
            flat = {f"{t}_rmse": v["rmse"] for t, v in val_metrics.items()}
            version = store.save_model(d, flat, description=f"AgentWeather 24h forecaster ({reason}) {run_id}")
        log.info("Registered %s version %s", MODEL_NAME, version)
    else:
        log.info("No target improved; keeping champion version %s", version)

    # ---- explainability + metric logging
    imps, samples = [], []
    for tgt in TARGETS:
        rf = M.make("random_forest", tgt, feat_cols)
        rf = new_models[tgt] if new_models[tgt].family == "random_forest" else rf.fit(frame, train)
        try:
            a, b = shap_tables(rf, frame, val, run_id, tgt)
            imps.append(a)
            samples.append(b)
        except Exception as exc:
            log.warning("SHAP failed for %s: %s", tgt, exc)
    trained_at = pd.Timestamp.now(tz="UTC").tz_localize(None)
    metrics["run_id"], metrics["trained_at"], metrics["reason"] = run_id, trained_at, reason
    metrics["n_train"], metrics["n_val"] = len(train), len(val)
    metrics["selected"] = metrics.apply(
        lambda r: int(decisions.get(r["target"], {}).get("selected") == r["model"]
                      and decisions.get(r["target"], {}).get("source") == "new"), axis=1)
    metrics["registered_version"] = int(version) if version is not None else -1
    store.insert(FG["model_metrics"], metrics, ["run_id", "target", "model"], "trained_at",
                 "Validation RMSE/MAE/R2 for every model family and target")
    if imps:
        si = pd.concat(imps, ignore_index=True)
        si["trained_at"] = trained_at
        store.insert(FG["shap"], si, ["run_id", "target", "feature"], "trained_at", "Mean |SHAP| per feature (Random Forest)")
        ss = pd.concat(samples, ignore_index=True)
        ss["trained_at"] = trained_at
        store.insert(FG["shap_samples"], ss, ["run_id", "target", "feature", "sample"], "trained_at", "SHAP sample values")

    summary = {"run_id": run_id, "registered": improved, "version": version, "decisions": decisions,
               "seconds": round(time.time() - t0, 1)}
    log.info("Training done: %s", json.dumps(summary, default=str))
    return summary


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reason", default="schedule")
    ap.add_argument("--families", default=",".join(M.FAMILIES))
    a = ap.parse_args()
    run(a.reason, a.families.split(","))


if __name__ == "__main__":
    main()
