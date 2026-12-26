"""US EPA AQI from particulate concentrations (µg/m³), using the 2024 PM2.5 breakpoints.

Both OpenWeather and Open-Meteo report PM2.5/PM10 concentrations, so computing AQI ourselves gives
one consistent definition across sources (OpenWeather's own index is a 1-5 scale, Open-Meteo's
us_aqi uses 24h averages). AQI = max(sub-index PM2.5, sub-index PM10).
"""
from __future__ import annotations

import numpy as np

# (C_low, C_high, I_low, I_high); bands are contiguous so interpolation has no gaps
PM25_BANDS = [
    (0.0, 9.0, 0, 50), (9.0, 35.4, 50, 100), (35.4, 55.4, 100, 150),
    (55.4, 125.4, 150, 200), (125.4, 225.4, 200, 300), (225.4, 325.4, 300, 500),
]
PM10_BANDS = [
    (0.0, 54.0, 0, 50), (54.0, 154.0, 50, 100), (154.0, 254.0, 100, 150),
    (254.0, 354.0, 150, 200), (354.0, 424.0, 200, 300), (424.0, 604.0, 300, 500),
]

AQI_CATEGORIES = [
    (50, "Good"), (100, "Moderate"), (150, "Unhealthy for Sensitive Groups"),
    (200, "Unhealthy"), (300, "Very Unhealthy"), (10_000, "Hazardous"),
]


def _sub_index(conc, bands):
    c = np.asarray(conc, dtype=float)
    out = np.full(c.shape, np.nan)
    for c_lo, c_hi, i_lo, i_hi in bands:
        m = (c >= c_lo) & (c <= c_hi) & np.isnan(out)
        out[m] = i_lo + (i_hi - i_lo) * (c[m] - c_lo) / (c_hi - c_lo)
    out[c > bands[-1][1]] = 500.0
    return out


def us_aqi(pm2_5, pm10):
    """Vectorised AQI. NaN in one pollutant falls back to the other; both NaN -> NaN."""
    a = _sub_index(pm2_5, PM25_BANDS)
    b = _sub_index(pm10, PM10_BANDS)
    return np.fmax(a, b)  # fmax ignores NaN


def aqi_category(aqi: float) -> str:
    if aqi is None or np.isnan(aqi):
        return "Unknown"
    for upper, name in AQI_CATEGORIES:
        if aqi <= upper:
            return name
    return "Hazardous"
