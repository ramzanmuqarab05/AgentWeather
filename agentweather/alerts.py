"""Fixed hazard rules for all six metrics, template messages (the LLM fallback) and alert-quality
evaluation against observations that arrive later."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import CITY

LEVELS = {"advisory": 1, "warning": 2, "danger": 3}


@dataclass(frozen=True)
class Rule:
    metric: str        # forecast target the rule reads
    level: str         # advisory | warning | danger
    op: str            # ">=" or "<="
    threshold: float
    hazard: str        # short name

    def hit(self, values) -> np.ndarray:
        v = np.asarray(values, dtype=float)
        return v >= self.threshold if self.op == ">=" else v <= self.threshold


RULES = [
    # Air quality (US EPA AQI)
    Rule("aqi", "advisory", ">=", 101, "Air quality unhealthy for sensitive groups"),
    Rule("aqi", "warning", ">=", 151, "Unhealthy air quality"),
    Rule("aqi", "danger", ">=", 201, "Very unhealthy air quality"),
    # Temperature (°C)
    Rule("temperature", "advisory", ">=", 35, "Heat"),
    Rule("temperature", "warning", ">=", 40, "Extreme heat"),
    Rule("temperature", "danger", ">=", 45, "Dangerous heat"),
    Rule("temperature", "advisory", "<=", 5, "Cold"),
    Rule("temperature", "warning", "<=", 0, "Freezing temperatures"),
    # Precipitation (mm/h) and rain probability
    Rule("precipitation", "advisory", ">=", 2.5, "Moderate rain"),
    Rule("precipitation", "warning", ">=", 7.6, "Heavy rain"),
    Rule("precipitation", "danger", ">=", 30, "Torrential rain / urban flooding"),
    Rule("rain", "advisory", ">=", 0.7, "Rain likely"),
    # Humidity (%)
    Rule("humidity", "advisory", ">=", 90, "Very humid / fog risk"),
    Rule("humidity", "advisory", "<=", 20, "Very dry air"),
    # UV index
    Rule("uv_index", "advisory", ">=", 6, "High UV"),
    Rule("uv_index", "warning", ">=", 8, "Very high UV"),
    Rule("uv_index", "danger", ">=", 11, "Extreme UV"),
    # Wind speed (m/s)
    Rule("wind_speed", "advisory", ">=", 10.8, "Strong winds"),
    Rule("wind_speed", "warning", ">=", 13.9, "Near-gale winds"),
    Rule("wind_speed", "danger", ">=", 17.2, "Gale-force winds"),
]

UNITS = {"aqi": "AQI", "temperature": "°C", "precipitation": "mm/h", "rain": "probability",
         "humidity": "%", "uv_index": "UV", "wind_speed": "m/s"}


def evaluate_rules(forecast: pd.DataFrame, run_id: str) -> list[dict]:
    """forecast: index forecast_time, columns = targets. One alert per (metric, direction):
    the most severe level reached in the next 24 hours."""
    alerts = []
    for metric in sorted({r.metric for r in RULES}):
        if metric not in forecast:
            continue
        vals = forecast[metric]
        for op in (">=", "<="):
            fired = [r for r in RULES if r.metric == metric and r.op == op and r.hit(vals).any()]
            if not fired:
                continue
            rule = max(fired, key=lambda r: LEVELS[r.level])
            mask = rule.hit(vals)
            times = vals.index[mask]
            peak = float(vals[mask].max() if op == ">=" else vals[mask].min())
            start = pd.Timestamp(times.min())
            alerts.append({
                "alert_id": f"{metric}|{rule.level}|{op}|{start:%Y-%m-%d}",
                "run_id": run_id, "metric": metric, "level": rule.level, "hazard": rule.hazard,
                "operator": op, "threshold": rule.threshold, "peak_value": round(peak, 2),
                "start_time": start, "end_time": pd.Timestamp(times.max()), "hours_affected": int(mask.sum()),
            })
    return sorted(alerts, key=lambda a: -LEVELS[a["level"]])


ADVICE = {
    "aqi": ("Limit long or intense outdoor activity.",
            "People with asthma, heart or lung disease, children and older adults should stay indoors and keep medicine at hand.",
            "Wear a well-fitted N95 mask, take breaks indoors and reduce heavy exertion."),
    "temperature": ("Stay hydrated and avoid the midday sun; check on neighbours.",
                    "Older adults, infants and people with chronic illness should stay in cool places.",
                    "Schedule heavy work for cooler hours, drink water every 15-20 minutes and rest in shade."),
    "precipitation": ("Avoid flooded roads and underpasses; secure loose items.",
                      "People with limited mobility should plan trips in advance and avoid travel during heavy rain.",
                      "Stop work near open drains, electrical lines and excavations during heavy rain."),
    "rain": ("Carry an umbrella and allow extra travel time.",
             "Plan medical or essential trips around the rain window.",
             "Plan outdoor tasks around the rain window and keep equipment covered."),
    "humidity": ("Expect muggy or foggy conditions; drive carefully if visibility drops.",
                 "People with respiratory conditions may feel discomfort; keep rooms ventilated.",
                 "Humid air reduces cooling by sweat; take more frequent rest breaks."),
    "uv_index": ("Use SPF 30+ sunscreen, sunglasses and a hat between 10:00 and 16:00.",
                 "Children and people with fair or sensitive skin should avoid direct midday sun.",
                 "Wear long sleeves and a wide-brim hat, reapply sunscreen every two hours."),
    "wind_speed": ("Secure loose objects and avoid standing near hoardings or weak structures.",
                   "People with respiratory conditions should be aware of wind-blown dust.",
                   "Suspend work at height and crane operations; secure scaffolding."),
}


def local_time(ts, tz: str = CITY.timezone) -> pd.Timestamp:
    """Stored times are tz-naive UTC; people read alerts in the city's local time."""
    return pd.Timestamp(ts).tz_localize("UTC").tz_convert(tz)


def template_messages(alert: dict, city: str) -> dict:
    gen, sens, work = ADVICE[alert["metric"]]
    unit = UNITS[alert["metric"]]
    peak = f"{alert['peak_value']:.0%}" if alert["metric"] == "rain" else f"{alert['peak_value']} {unit}"
    when = f"{local_time(alert['start_time']):%a %H:%M} to {local_time(alert['end_time']):%a %H:%M} local time"
    head = f"{alert['level'].upper()}: {alert['hazard']} expected in {city} ({when}, peak {peak})."
    return {"general_public": f"{head} {gen}", "sensitive_groups": f"{head} {sens}",
            "outdoor_workers": f"{head} {work}"}


# ----------------------------------------------------------------------------- evaluation
def evaluate_alert_quality(alerts: pd.DataFrame, features: pd.DataFrame) -> dict:
    """Precision: share of issued alerts whose hazard was actually observed in the alert window.
    Recall: share of observed hazard days (metric, level, day) that were preceded by an alert."""
    if features.empty:
        return {}
    obs = features.set_index("timestamp").sort_index()
    now = obs.index.max()
    res = {"alerts_evaluated": 0, "true_alerts": 0, "precision": np.nan, "recall": np.nan,
           "hazard_days_observed": 0, "hazard_days_alerted": 0}
    if alerts is not None and not alerts.empty:
        done = alerts[pd.to_datetime(alerts["end_time"]) <= now].drop_duplicates("alert_id")
        hits = 0
        for _, a in done.iterrows():
            rule = next(r for r in RULES if r.metric == a["metric"] and r.level == a["level"] and r.op == a["operator"])
            window = obs.loc[pd.Timestamp(a["start_time"]) - pd.Timedelta(hours=3):
                             pd.Timestamp(a["end_time"]) + pd.Timedelta(hours=3), a["metric"]]
            hits += int(rule.hit(window).any())
        res.update(alerts_evaluated=len(done), true_alerts=hits,
                   precision=hits / len(done) if len(done) else np.nan)
    # recall over the period covered by the alert log
    if alerts is not None and not alerts.empty:
        start = pd.to_datetime(alerts["created_at"]).min()
        period = obs.loc[start:now]
        observed, alerted = 0, 0
        for r in RULES:
            if r.metric not in period:
                continue
            days = pd.Index(period.index[r.hit(period[r.metric])].normalize().unique())
            for d in days:
                observed += 1
                prior = alerts[(alerts["metric"] == r.metric) &
                               (alerts["level"].map(LEVELS) >= LEVELS[r.level]) &
                               (pd.to_datetime(alerts["start_time"]).dt.normalize() <= d) &
                               (pd.to_datetime(alerts["end_time"]).dt.normalize() >= d)]
                alerted += int(not prior.empty)
        res.update(hazard_days_observed=observed, hazard_days_alerted=alerted,
                   recall=alerted / observed if observed else np.nan)
    return res
