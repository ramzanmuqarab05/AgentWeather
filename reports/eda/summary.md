# EDA — Karachi

9,613 hourly rows, 2025-11-14 to 2026-12-19 (Asia/Karachi).

| metric | mean | std | min | p50 | p95 | max | imputed | lag-24 autocorr | peak hour (local) |
|---|---|---|---|---|---|---|---|---|---|
| aqi | 89.03 | 25.59 | 19.44 | 82.39 | 148.75 | 389.78 | 0.0% | 0.60 | 9 |
| temperature | 26.25 | 4.62 | 9.30 | 27.10 | 32.74 | 41.20 | 0.0% | 0.97 | 14 |
| precipitation | 0.01 | 0.14 | 0.00 | 0.00 | 0.10 | 7.80 | 0.0% | 0.01 | 15 |
| humidity | 65.03 | 20.36 | 7.00 | 69.00 | 91.00 | 100.00 | 0.0% | 0.83 | 6 |
| uv_index | 1.59 | 2.51 | 0.00 | 0.00 | 7.22 | 11.70 | 0.0% | 0.98 | 12 |
| wind_speed | 2.95 | 1.23 | 0.05 | 2.87 | 5.10 | 6.95 | 0.0% | 0.71 | 15 |
| wind_direction | 214.80 | 92.91 | 0.00 | 245.00 | 329.00 | 359.00 | — | 0.56 | 20 |

Rainy hours (>= 0.1 mm): 5.8%. Strongest correlations with AQI: pressure +0.42, wind_speed -0.37, temperature -0.33

Figures: [aqi](aqi.png), [temperature](temperature.png), [precipitation](precipitation.png), [humidity](humidity.png), [uv_index](uv_index.png), [wind_speed](wind_speed.png), [wind_direction](wind_direction.png), [correlation](correlation.png).
