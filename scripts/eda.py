"""Exploratory data analysis for every metric, before modelling.

    python scripts/eda.py            # reads the feature store, writes reports/eda/*.png + summary.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agentweather.config import CITY, FG  # noqa: E402
from agentweather.store import get_store  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "reports" / "eda"
METRICS = {"aqi": "AQI", "temperature": "Temperature (°C)", "precipitation": "Precipitation (mm/h)",
           "humidity": "Humidity (%)", "uv_index": "UV index", "wind_speed": "Wind speed (m/s)",
           "wind_direction": "Wind direction (°)"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = get_store().read(FG["features"]).sort_values("timestamp").drop_duplicates("timestamp")
    df["local"] = pd.to_datetime(df["timestamp"]).dt.tz_localize("UTC").dt.tz_convert(CITY.timezone)
    df["wind_direction"] = (np.degrees(np.arctan2(df["wind_dir_sin"], df["wind_dir_cos"])) + 360) % 360
    df = df.set_index("local")
    lines = [f"# Data summary: {CITY.name}", "",
             f"{len(df):,} hourly rows, {df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d} ({CITY.timezone}).", "",
             "| metric | mean | std | min | p50 | p95 | max | imputed | lag-24 autocorr | peak hour (local) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for m, label in METRICS.items():
        s = df[m]
        fig, ax = plt.subplots(2, 2, figsize=(12, 7))
        s.resample("D").mean().plot(ax=ax[0, 0], title=f"{label}: daily mean")
        s.plot.hist(bins=60, ax=ax[0, 1], title="distribution")
        s.groupby(s.index.hour).agg(["mean", "std"]).plot(ax=ax[1, 0], title="diurnal profile (local hour)", y="mean",
                                                          yerr="std", legend=False)
        pd.Series([s.autocorr(l) for l in range(1, 73)], index=range(1, 73)).plot.bar(
            ax=ax[1, 1], title="autocorrelation by lag (h)", xticks=range(0, 72, 12))
        fig.tight_layout()
        fig.savefig(OUT / f"{m}.png", dpi=90)
        plt.close(fig)
        imp = f"{df[f'imp_{m}'].mean():.1%}" if f"imp_{m}" in df else "n/a"
        q = s.quantile([0.5, 0.95])
        lines.append(f"| {m} | {s.mean():.2f} | {s.std():.2f} | {s.min():.2f} | {q[0.5]:.2f} | {q[0.95]:.2f} | "
                     f"{s.max():.2f} | {imp} | {s.autocorr(24):.2f} | {s.groupby(s.index.hour).mean().idxmax()} |")
    corr_cols = ["aqi", "pm2_5", "temperature", "humidity", "precipitation", "uv_index", "wind_speed", "pressure", "cloud_cover"]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="RdBu", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_cols)), corr_cols, rotation=45, ha="right")
    ax.set_yticks(range(len(corr_cols)), corr_cols)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(OUT / "correlation.png", dpi=90)
    plt.close(fig)
    rainy = (df["precipitation"] >= 0.1).mean()
    lines += ["", f"Rainy hours (>= 0.1 mm): {rainy:.1%}. Strongest correlations with AQI: " +
              ", ".join(f"{k} {v:+.2f}" for k, v in corr["aqi"].drop(["aqi", "pm2_5"]).sort_values(key=abs, ascending=False).head(3).items()),
              "", "Figures: " + ", ".join(f"[{m}]({m}.png)" for m in METRICS) + ", [correlation](correlation.png)."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
