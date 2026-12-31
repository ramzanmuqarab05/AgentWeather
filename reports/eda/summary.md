# Data summary: Karachi

8,896 hourly rows, 2025-12-26 to 2026-12-31 (Asia/Karachi).

| metric | mean | std | min | p50 | p95 | max | imputed | lag-24 autocorr | peak hour (local) |
|---|---|---|---|---|---|---|---|---|---|
| aqi | 87.26 | 24.49 | 19.44 | 81.06 | 143.00 | 389.78 | 0.0% | 0.60 | 9 |
| temperature | 26.44 | 4.72 | 8.40 | 27.40 | 32.82 | 41.20 | 0.0% | 0.97 | 14 |
| precipitation | 0.01 | 0.15 | 0.00 | 0.00 | 0.10 | 7.80 | 0.0% | 0.01 | 15 |
| humidity | 66.18 | 20.06 | 7.00 | 70.00 | 91.00 | 100.00 | 0.0% | 0.83 | 6 |
| uv_index | 1.62 | 2.55 | 0.00 | 0.00 | 7.40 | 11.70 | 0.0% | 0.98 | 12 |
| wind_speed | 3.04 | 1.23 | 0.05 | 2.97 | 5.15 | 6.95 | 0.0% | 0.70 | 15 |
| wind_direction | 222.42 | 86.76 | 0.00 | 247.00 | 329.00 | 359.00 | n/a | 0.53 | 21 |

Rainy hours (>= 0.1 mm): 6.3%. Strongest correlations with AQI: pressure +0.40, wind_speed -0.37, temperature -0.27

Figures: [aqi](aqi.png), [temperature](temperature.png), [precipitation](precipitation.png), [humidity](humidity.png), [uv_index](uv_index.png), [wind_speed](wind_speed.png), [wind_direction](wind_direction.png), [correlation](correlation.png).
