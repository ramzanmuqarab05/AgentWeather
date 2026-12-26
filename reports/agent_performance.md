# Agent and model performance
Generated 2026-12-26 13:30 UTC

## Latest training run: validation RMSE (lower is better)

| target | lstm | naive | random_forest | ridge | sarimax |
|---|---|---|---|---|---|
| aqi | 24.758 | 27.099 | 26.410 | 26.822 | 29.371 |
| humidity | 16.286 | 17.116 | 16.376 | 17.362 | 21.173 |
| precipitation | 0.050 | 0.054 | 0.052 | 0.041 | 0.044 |
| rain | 0.110 | 0.131 | 0.107 | 0.102 | 0.168 |
| temperature | 1.359 | 1.352 | 1.383 | 1.378 | 2.333 |
| uv_index | 0.214 | 0.173 | 0.208 | 0.227 | 0.587 |
| wind_dir_cos | 0.473 | 0.468 | 0.480 | 0.443 | 0.747 |
| wind_dir_sin | 0.612 | 0.635 | 0.603 | 0.583 | 0.883 |
| wind_direction | 56.275 | 53.257 | 57.910 | 52.876 | 87.113 |
| wind_speed | 0.855 | 0.836 | 0.869 | 0.767 | 1.035 |

## Validation R²

| target | lstm | naive | random_forest | ridge | sarimax |
|---|---|---|---|---|---|
| aqi | 0.210 | 0.053 | 0.101 | 0.073 | -0.112 |
| humidity | 0.511 | 0.460 | 0.506 | 0.445 | 0.174 |
| precipitation | -0.726 | -0.967 | -0.840 | -0.131 | -0.292 |
| rain | -0.186 | -0.684 | -0.123 | -0.022 | -1.783 |
| temperature | 0.917 | 0.918 | 0.914 | 0.915 | 0.756 |
| uv_index | 0.988 | 0.992 | 0.988 | 0.986 | 0.907 |
| wind_dir_cos | 0.403 | 0.416 | 0.386 | 0.477 | -0.490 |
| wind_dir_sin | 0.148 | 0.083 | 0.174 | 0.227 | -0.771 |
| wind_direction | 0.276 | 0.250 | 0.280 | 0.352 | -0.631 |
| wind_speed | -0.237 | -0.183 | -0.278 | 0.004 | -0.812 |

## Best model skill over the 24h-persistence baseline

| target | best_rmse | naive_rmse | skill |
|---|---|---|---|
| aqi | 24.758 | 27.099 | 0.086 |
| humidity | 16.286 | 17.116 | 0.049 |
| precipitation | 0.041 | 0.054 | 0.242 |
| rain | 0.102 | 0.131 | 0.221 |
| temperature | 1.359 | 1.352 | -0.005 |
| uv_index | 0.208 | 0.173 | -0.203 |
| wind_dir_cos | 0.443 | 0.468 | 0.054 |
| wind_dir_sin | 0.583 | 0.635 | 0.082 |
| wind_direction | 52.876 | 53.257 | 0.007 |
| wind_speed | 0.767 | 0.836 | 0.083 |

Training runs logged: 2 (reasons: backfill, schedule)

## Alert quality

- Distinct alerts: 1 (advisory: 1)
- By metric: aqi: 1
- Message source: llm:openai/gpt-oss-120b: 1
- Precision (finished alerts confirmed by observations ±3h): n/a of 0
- Recall (observed hazard days alerted): 0% of 1

## Drift detection

- Checks run: 16, drift events: 0 (data: 0, model: 0)
- Retrain requests: 0

| drift_type | metric | checks | mean_score | max_score | threshold | events |
|---|---|---|---|---|---|---|
| data | aqi | 2 | 0.147 | 0.151 | 1.986 | 0 |
| data | humidity | 2 | 0.828 | 0.895 | 1.252 | 0 |
| data | pm2_5 | 2 | 0.147 | 0.151 | 1.990 | 0 |
| data | precipitation | 2 | 0.000 | 0.000 | 0.460 | 0 |
| data | pressure | 2 | 2.870 | 2.942 | 4.815 | 0 |
| data | temperature | 2 | 0.189 | 0.190 | 1.806 | 0 |
| data | uv_index | 2 | 0.014 | 0.017 | 0.250 | 0 |
| data | wind_speed | 2 | 0.116 | 0.125 | 1.754 | 0 |

## LLM calls

- Calls: 1, success rate 100%
- Latency (successful): p50 623 ms, p95 623 ms

| agent | model | status | calls |
|---|---|---|---|
| report_agent | openai/gpt-oss-120b | success | 1 |

Agent graph runs: 2; runs with errors: 0
