# Agent and model performance
Generated 2026-12-26 14:21 UTC

## Latest training run: validation RMSE (lower is better)

| target | lstm | naive | random_forest | ridge | sarimax |
|---|---|---|---|---|---|
| aqi | 25.066 | 27.089 | 26.448 | 26.793 | 29.228 |
| humidity | 16.137 | 17.106 | 16.463 | 17.323 | 21.206 |
| precipitation | 0.051 | 0.054 | 0.051 | 0.041 | 0.044 |
| rain | 0.110 | 0.131 | 0.107 | 0.102 | 0.169 |
| temperature | 1.354 | 1.356 | 1.365 | 1.392 | 2.353 |
| uv_index | 0.205 | 0.173 | 0.206 | 0.226 | 0.586 |
| wind_dir_cos | 0.467 | 0.467 | 0.480 | 0.445 | 0.744 |
| wind_dir_sin | 0.627 | 0.635 | 0.605 | 0.583 | 0.883 |
| wind_direction | 56.983 | 53.207 | 57.671 | 52.942 | 86.928 |
| wind_speed | 0.845 | 0.833 | 0.857 | 0.763 | 1.029 |

## Validation R²

| target | lstm | naive | random_forest | ridge | sarimax |
|---|---|---|---|---|---|
| aqi | 0.193 | 0.058 | 0.102 | 0.078 | -0.097 |
| humidity | 0.522 | 0.463 | 0.503 | 0.450 | 0.175 |
| precipitation | -0.754 | -0.967 | -0.794 | -0.130 | -0.293 |
| rain | -0.182 | -0.684 | -0.117 | -0.021 | -1.821 |
| temperature | 0.918 | 0.918 | 0.917 | 0.913 | 0.752 |
| uv_index | 0.989 | 0.992 | 0.989 | 0.986 | 0.907 |
| wind_dir_cos | 0.416 | 0.415 | 0.383 | 0.470 | -0.485 |
| wind_dir_sin | 0.104 | 0.083 | 0.166 | 0.226 | -0.772 |
| wind_direction | 0.260 | 0.249 | 0.275 | 0.348 | -0.629 |
| wind_speed | -0.217 | -0.181 | -0.250 | 0.008 | -0.802 |

## Best model skill over the 24h-persistence baseline

| target | best_rmse | naive_rmse | skill |
|---|---|---|---|
| aqi | 25.066 | 27.089 | 0.075 |
| humidity | 16.137 | 17.106 | 0.057 |
| precipitation | 0.041 | 0.054 | 0.242 |
| rain | 0.102 | 0.131 | 0.221 |
| temperature | 1.354 | 1.356 | 0.001 |
| uv_index | 0.205 | 0.173 | -0.182 |
| wind_dir_cos | 0.445 | 0.467 | 0.048 |
| wind_dir_sin | 0.583 | 0.635 | 0.081 |
| wind_direction | 52.942 | 53.207 | 0.005 |
| wind_speed | 0.763 | 0.833 | 0.084 |

Training runs logged: 3 (reasons: backfill, drift, schedule)

## Alert quality

- Distinct alerts: 2 (advisory: 2)
- By metric: aqi: 1, humidity: 1
- Message source: llm:openai/gpt-oss-120b: 2
- Precision (finished alerts confirmed by observations ±3h): n/a of 0
- Recall (observed hazard days alerted): 0% of 1

## Drift detection

- Checks run: 33, drift events: 1 (data: 0, model: 1)
- Retrain requests: 1

| drift_type | metric | checks | mean_score | max_score | threshold | events |
|---|---|---|---|---|---|---|
| data | aqi | 3 | 0.167 | 0.206 | 1.986 | 0 |
| data | humidity | 3 | 0.916 | 1.093 | 1.252 | 0 |
| data | pm2_5 | 3 | 0.167 | 0.206 | 1.990 | 0 |
| data | precipitation | 3 | 0.000 | 0.000 | 0.460 | 0 |
| data | pressure | 3 | 2.896 | 2.949 | 4.815 | 0 |
| data | temperature | 3 | 0.190 | 0.192 | 1.806 | 0 |
| data | uv_index | 3 | 0.013 | 0.017 | 0.250 | 0 |
| data | wind_speed | 3 | 0.122 | 0.132 | 1.754 | 0 |
| model | aqi | 1 | 1.106 | 1.106 | 1.500 | 0 |
| model | humidity | 1 | 0.978 | 0.978 | 1.500 | 0 |
| model | precipitation | 1 | 0.262 | 0.262 | 1.500 | 0 |
| model | rain | 1 | 0.435 | 0.435 | 1.500 | 0 |
| model | temperature | 1 | 2.060 | 2.060 | 1.500 | 1 |
| model | uv_index | 1 | 1.250 | 1.250 | 1.500 | 0 |
| model | wind_dir_cos | 1 | 1.466 | 1.466 | 1.500 | 0 |
| model | wind_dir_sin | 1 | 0.728 | 0.728 | 1.500 | 0 |
| model | wind_speed | 1 | 0.761 | 0.761 | 1.500 | 0 |

## LLM calls

- Calls: 3, success rate 100%
- Latency (successful): p50 566 ms, p95 617 ms

| agent | model | status | calls |
|---|---|---|---|
| alert_agent | openai/gpt-oss-120b | success | 1 |
| report_agent | openai/gpt-oss-120b | success | 2 |

Agent graph runs: 3; runs with errors: 0
