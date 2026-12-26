# Agent and model performance
Generated 2026-12-19 12:20 UTC

## Latest training run: validation RMSE (lower is better)

| target | lstm | naive | random_forest | ridge | sarimax |
|---|---|---|---|---|---|
| aqi | 25.644 | 24.750 | 23.588 | 22.885 | 27.030 |
| humidity | 14.045 | 15.669 | 13.939 | 14.858 | 19.872 |
| precipitation | 0.041 | 0.053 | 0.045 | 0.039 | 0.046 |
| rain | 0.129 | 0.158 | 0.124 | 0.116 | 0.219 |
| temperature | 1.222 | 1.243 | 1.279 | 1.296 | 1.943 |
| uv_index | 0.271 | 0.285 | 0.279 | 0.296 | 0.518 |
| wind_dir_cos | 0.398 | 0.429 | 0.385 | 0.374 | 0.681 |
| wind_dir_sin | 0.587 | 0.588 | 0.542 | 0.511 | 0.805 |
| wind_direction | 49.386 | 48.855 | 47.985 | 45.119 | 79.458 |
| wind_speed | 0.825 | 0.853 | 0.719 | 0.706 | 1.065 |

## Validation R²

| target | lstm | naive | random_forest | ridge | sarimax |
|---|---|---|---|---|---|
| aqi | 0.081 | 0.144 | 0.222 | 0.268 | -0.021 |
| humidity | 0.633 | 0.544 | 0.639 | 0.590 | 0.266 |
| precipitation | -0.196 | -0.972 | -0.452 | -0.049 | -0.516 |
| rain | -0.206 | -0.803 | -0.105 | 0.035 | -2.451 |
| temperature | 0.915 | 0.912 | 0.907 | 0.904 | 0.784 |
| uv_index | 0.983 | 0.981 | 0.982 | 0.979 | 0.937 |
| wind_dir_cos | 0.580 | 0.513 | 0.607 | 0.628 | -0.229 |
| wind_dir_sin | 0.209 | 0.207 | 0.326 | 0.400 | -0.485 |
| wind_direction | 0.394 | 0.360 | 0.466 | 0.514 | -0.357 |
| wind_speed | 0.173 | 0.116 | 0.371 | 0.394 | -0.379 |

## Best model skill over the 24h-persistence baseline

| target | best_rmse | naive_rmse | skill |
|---|---|---|---|
| aqi | 22.885 | 24.750 | 0.075 |
| humidity | 13.939 | 15.669 | 0.110 |
| precipitation | 0.039 | 0.053 | 0.271 |
| rain | 0.116 | 0.158 | 0.268 |
| temperature | 1.222 | 1.243 | 0.017 |
| uv_index | 0.271 | 0.285 | 0.049 |
| wind_dir_cos | 0.374 | 0.429 | 0.127 |
| wind_dir_sin | 0.511 | 0.588 | 0.130 |
| wind_direction | 45.119 | 48.855 | 0.076 |
| wind_speed | 0.706 | 0.853 | 0.172 |

Training runs logged: 1 (reasons: backfill)

## Alert quality

- Distinct alerts: 1 (advisory: 1)
- By metric: aqi: 1
- Message source: template_fallback: 1
- Precision (finished alerts confirmed by observations ±3h): n/a of 0
- Recall (observed hazard days alerted): n/a of 0

## Drift detection

- Checks run: 16, drift events: 0 (data: 0, model: 0)
- Retrain requests: 0

| drift_type | metric | checks | mean_score | max_score | threshold | events |
|---|---|---|---|---|---|---|
| data | aqi | 2 | 0.050 | 0.050 | 1.928 | 0 |
| data | humidity | 2 | 0.748 | 0.748 | 1.555 | 0 |
| data | pm2_5 | 2 | 0.049 | 0.049 | 1.929 | 0 |
| data | precipitation | 2 | 0.000 | 0.000 | 0.268 | 0 |
| data | pressure | 2 | 0.372 | 0.372 | 4.126 | 0 |
| data | temperature | 2 | 0.333 | 0.333 | 1.810 | 0 |
| data | uv_index | 2 | 0.008 | 0.008 | 0.250 | 0 |
| data | wind_speed | 2 | 0.242 | 0.242 | 1.866 | 0 |

## LLM calls

- Calls: 2, success rate 0%
- No successful calls

| agent | model | status | calls |
|---|---|---|---|
| alert_agent | none | skipped_no_key | 1 |
| report_agent | none | skipped_no_key | 1 |

Agent graph runs: 2; runs with errors: 0
