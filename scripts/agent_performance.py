"""Agent performance summary for the report: model scores, alert quality, drift detection and
LLM call failures, straight from the Feature Store.

    python scripts/agent_performance.py > reports/agent_performance.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agentweather.alerts import evaluate_alert_quality  # noqa: E402
from agentweather.config import FG  # noqa: E402
from agentweather.store import get_store  # noqa: E402


def pct(x) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.0%}"


def md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_none_"
    cols = list(df.columns)
    rows = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(rows)


def main():
    s = get_store()
    feats = s.read(FG["features"])
    metrics = s.read(FG["model_metrics"])
    alerts = s.read(FG["alerts"])
    calls = s.read(FG["calls"])
    drift = s.read(FG["drift"])
    runs = s.read(FG["ledger_runs"])
    out = ["# Agent and model performance", f"Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC", ""]

    if not metrics.empty:
        last = metrics[metrics["trained_at"] == metrics["trained_at"].max()]
        out += ["## Latest training run: validation RMSE (lower is better)", "",
                md(last.pivot_table(index="target", columns="model", values="rmse").round(3).reset_index()), "",
                "## Validation R²", "", md(last.pivot_table(index="target", columns="model", values="r2").round(3).reset_index()), ""]
        naive = last[last["model"] == "naive"].set_index("target")["rmse"]
        best = last[last["model"] != "naive"].groupby("target")["rmse"].min()
        out += ["## Best model skill over the 24h-persistence baseline", "",
                md(pd.DataFrame({"target": best.index, "best_rmse": best.values, "naive_rmse": naive[best.index].values,
                                 "skill": (1 - best / naive[best.index]).values}).round(3)), "",
                f"Training runs logged: {metrics['run_id'].nunique()} (reasons: {', '.join(sorted(metrics['reason'].unique()))})", ""]

    q = evaluate_alert_quality(alerts, feats)
    out += ["## Alert quality", ""]
    if alerts.empty:
        out += ["No alerts issued yet.", ""]
    else:
        uniq = alerts.drop_duplicates("alert_id")
        out += [f"- Distinct alerts: {len(uniq)} ({', '.join(f'{k}: {v}' for k, v in uniq['level'].value_counts().items())})",
                f"- By metric: {', '.join(f'{k}: {v}' for k, v in uniq['metric'].value_counts().items())}",
                f"- Message source: {', '.join(f'{k}: {v}' for k, v in uniq['message_source'].value_counts().items())}",
                f"- Precision (finished alerts confirmed by observations ±3h): {pct(q.get('precision', np.nan))} of {q.get('alerts_evaluated', 0)}",
                f"- Recall (observed hazard days alerted): {pct(q.get('recall', np.nan))} of {q.get('hazard_days_observed', 0)}", ""]

    out += ["## Drift detection", ""]
    if drift.empty:
        out += ["No drift checks yet.", ""]
    else:
        det = drift[drift["detected"] == 1]
        out += [f"- Checks run: {len(drift)}, drift events: {len(det)} "
                f"(data: {int((det['drift_type'] == 'data').sum())}, model: {int((det['drift_type'] == 'model').sum())})",
                f"- Retraining runs started: {det.loc[det['action_taken'].str.contains('retrain_dispatched|retrain_requested'), 'run_id'].nunique()}", "",
                md(drift.groupby(["drift_type", "metric"]).agg(checks=("score", "size"), mean_score=("score", "mean"),
                                                              max_score=("score", "max"), threshold=("threshold", "last"),
                                                              events=("detected", "sum")).reset_index().round(3)), ""]

    out += ["## LLM calls", ""]
    if calls.empty:
        out += ["No LLM calls logged.", ""]
    else:
        ok = calls[calls["status"] == "success"]
        out += [f"- Calls: {len(calls)}, success rate {len(ok) / len(calls):.0%}",
                f"- Latency (successful): p50 {ok['latency_ms'].median():.0f} ms, p95 {ok['latency_ms'].quantile(0.95):.0f} ms" if len(ok) else "- No successful calls",
                "", md(calls.groupby(["agent", "model", "status"]).size().rename("calls").reset_index()), ""]
    if not runs.empty:
        out += [f"Agent graph runs: {len(runs)}; runs with errors: {int((runs['errors'] != '[]').sum())}"]
    print("\n".join(out))


if __name__ == "__main__":
    main()
