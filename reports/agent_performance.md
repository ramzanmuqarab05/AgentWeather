# Agent and model performance
Generated 2026-12-31 16:36 UTC

## Latest training run: validation RMSE (lower is better)

| target | lstm | naive | random_forest | ridge | sarimax |
|---|---|---|---|---|---|
| aqi | 24.490 | 26.865 | 26.956 | 26.890 | 27.234 |
| humidity | 19.743 | 16.784 | 16.868 | 17.326 | 21.879 |
| precipitation | 0.048 | 0.054 | 0.051 | 0.040 | 0.040 |
| rain | 0.111 | 0.130 | 0.106 | 0.102 | 0.130 |
| temperature | 1.402 | 1.393 | 1.428 | 1.458 | 2.697 |
| uv_index | 0.229 | 0.170 | 0.195 | 0.220 | 0.610 |
| wind_dir_cos | 0.482 | 0.455 | 0.471 | 0.441 | 0.728 |
| wind_dir_sin | 0.589 | 0.627 | 0.630 | 0.559 | 0.928 |
| wind_direction | 53.017 | 52.171 | 57.775 | 51.513 | 89.666 |
| wind_speed | 0.842 | 0.887 | 0.819 | 0.799 | 0.983 |

## Validation R²

| target | lstm | naive | random_forest | ridge | sarimax |
|---|---|---|---|---|---|
| aqi | 0.218 | 0.059 | 0.053 | 0.057 | 0.033 |
| humidity | 0.294 | 0.490 | 0.485 | 0.456 | 0.133 |
| precipitation | -0.607 | -0.967 | -0.799 | -0.119 | -0.114 |
| rain | -0.227 | -0.684 | -0.119 | -0.027 | -0.681 |
| temperature | 0.925 | 0.926 | 0.922 | 0.919 | 0.723 |
| uv_index | 0.985 | 0.992 | 0.989 | 0.986 | 0.894 |
| wind_dir_cos | 0.335 | 0.406 | 0.363 | 0.444 | -0.519 |
| wind_dir_sin | 0.245 | 0.143 | 0.135 | 0.319 | -0.877 |
| wind_direction | 0.290 | 0.274 | 0.249 | 0.381 | -0.698 |
| wind_speed | -0.034 | -0.147 | 0.020 | 0.068 | -0.412 |

## Best model skill over the 24h-persistence baseline

| target | best_rmse | naive_rmse | skill |
|---|---|---|---|
| aqi | 24.490 | 26.865 | 0.088 |
| humidity | 16.868 | 16.784 | -0.005 |
| precipitation | 0.040 | 0.054 | 0.247 |
| rain | 0.102 | 0.130 | 0.219 |
| temperature | 1.402 | 1.393 | -0.006 |
| uv_index | 0.195 | 0.170 | -0.149 |
| wind_dir_cos | 0.441 | 0.455 | 0.032 |
| wind_dir_sin | 0.559 | 0.627 | 0.109 |
| wind_direction | 51.513 | 52.171 | 0.013 |
| wind_speed | 0.799 | 0.887 | 0.099 |

Training runs logged: 15 (reasons: backfill, drift, schedule)

## Alert quality

- Distinct alerts: 8 (advisory: 8)
- By metric: humidity: 4, aqi: 4
- Message source: llm:openai/gpt-oss-120b: 8
- Precision (finished alerts confirmed by observations ±3h): 71% of 7
- Recall (observed hazard days alerted): 75% of 8

## Drift detection

- Checks run: 339, drift events: 46 (data: 27, model: 19)
- Retraining runs started: 8

| drift_type | metric | checks | mean_score | max_score | threshold | events |
|---|---|---|---|---|---|---|
| data | aqi | 21 | 0.990 | 2.603 | 1.982 | 5 |
| data | humidity | 21 | 3.253 | 5.662 | 1.252 | 17 |
| data | pm2_5 | 21 | 0.990 | 2.603 | 1.986 | 5 |
| data | precipitation | 21 | 0.040 | 0.057 | 0.452 | 0 |
| data | pressure | 21 | 2.298 | 3.008 | 4.771 | 0 |
| data | temperature | 21 | 0.302 | 0.513 | 1.802 | 0 |
| data | uv_index | 21 | 0.012 | 0.017 | 0.250 | 0 |
| data | wind_speed | 21 | 0.236 | 0.552 | 1.752 | 0 |
| model | aqi | 19 | 0.933 | 1.186 | 1.500 | 0 |
| model | humidity | 19 | 0.781 | 1.068 | 1.500 | 0 |
| model | precipitation | 19 | 0.151 | 0.366 | 1.500 | 0 |
| model | rain | 19 | 0.297 | 0.474 | 1.500 | 0 |
| model | temperature | 19 | 1.563 | 2.212 | 1.500 | 10 |
| model | uv_index | 19 | 0.881 | 1.250 | 1.500 | 0 |
| model | wind_dir_cos | 19 | 1.155 | 1.466 | 1.500 | 0 |
| model | wind_dir_sin | 19 | 0.740 | 0.796 | 1.500 | 0 |
| model | wind_speed | 19 | 1.403 | 1.796 | 1.500 | 9 |

## LLM calls

- Calls: 15, success rate 100%
- Latency (successful): p50 566 ms, p95 733 ms

| agent | model | status | calls |
|---|---|---|---|
| alert_agent | openai/gpt-oss-120b | success | 7 |
| report_agent | openai/gpt-oss-120b | success | 8 |

Agent graph runs: 21; runs with errors: 0
