# EDA — Karachi

8,768 hourly rows, 2025-12-26 to 2026-12-26 (Asia/Karachi).

| metric | mean | std | min | p50 | p95 | max | imputed | lag-24 autocorr | peak hour (local) |
|---|---|---|---|---|---|---|---|---|---|
| aqi | 87.30 | 24.56 | 19.44 | 81.06 | 143.57 | 389.78 | 0.0% | 0.60 | 9 |
| temperature | 26.58 | 4.58 | 9.30 | 27.50 | 32.90 | 41.20 | 0.0% | 0.97 | 14 |
| precipitation | 0.01 | 0.15 | 0.00 | 0.00 | 0.10 | 7.80 | 0.0% | 0.01 | 15 |
| humidity | 66.81 | 19.50 | 7.00 | 70.00 | 91.00 | 100.00 | 0.0% | 0.82 | 6 |
| uv_index | 1.63 | 2.56 | 0.00 | 0.00 | 7.40 | 11.70 | 0.0% | 0.98 | 12 |
| wind_speed | 3.04 | 1.24 | 0.05 | 2.97 | 5.15 | 6.95 | 0.0% | 0.71 | 15 |
| wind_direction | 224.02 | 85.13 | 0.00 | 247.00 | 329.00 | 359.00 | — | 0.53 | 21 |

Rainy hours (>= 0.1 mm): 6.4%. Strongest correlations with AQI: pressure +0.41, wind_speed -0.38, temperature -0.28

Figures: [aqi](aqi.png), [temperature](temperature.png), [precipitation](precipitation.png), [humidity](humidity.png), [uv_index](uv_index.png), [wind_speed](wind_speed.png), [wind_direction](wind_direction.png), [correlation](correlation.png).
