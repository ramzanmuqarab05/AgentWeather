# AgentWeather: Project Report

Muhammad Ramzan, 10Pearls Shine data science internship

[ramzanmuqarab05@gmail.com](mailto:ramzanmuqarab05@gmail.com) | [LinkedIn](https://www.linkedin.com/in/muhammad-ramzan-b16860369) | [Instagram](https://www.instagram.com/btw.mrkhan) | [GitHub](https://github.com/ramzanmuqarab05)

City: Karachi, Pakistan. Results up to 31 December 2026.

## 1. Introduction

The goal of this project is to predict the weather and air quality in Karachi one day ahead, and to
explain the forecast in words that anyone can understand.

The system predicts AQI, temperature, rain, humidity, UV index and wind. It runs in the cloud without
a server of its own. Scheduled jobs collect the data and train the models, and four AI agents turn the
forecasts into alerts and reports. A dashboard shows the results.

The results come from the live system between 26 and 31 December 2026: one year of past data,
15 training runs and 21 agent runs. The dashboard is at
[agentweather-khi.streamlit.app](https://agentweather-khi.streamlit.app). More detail is in
[agent_performance.md](reports/agent_performance.md) and the [data summary](reports/eda/summary.md).

## 2. Data

### Sources

| Source | What I use it for |
|---|---|
| Open-Meteo | Weather, particle pollution and UV index, for both past and new data |
| OpenWeather | Current weather as a backup, and pollution data |
| AQICN | AQI from the University of Karachi station, used only when the other pollution data is missing |

The past data covers 26 December 2025 to 31 December 2026, which is 8,896 hourly rows.

### Joining the sources

Each hour becomes one row.

- Weather: Open-Meteo is used first and OpenWeather fills the gaps. Open-Meteo gives free past
  data, so the models are trained and used on data from the same source.
- Pollution: PM2.5 and PM10 are averaged across the sources. AQI is then calculated with the US EPA
  formula, because each source has its own way of reporting AQI.
- Chance of rain: an hour counts as rainy if it has at least 0.1 mm of rain.
- Wind direction: this is stored as sine and cosine. Otherwise 359° and 0° would look far apart,
  although they are almost the same direction.

### Filling missing values

- A gap of up to 3 hours is filled with a straight line between the known values.
- A longer gap is filled with the value from the same hour on a nearby day. This keeps the normal daily
  pattern.
- Every filled value is marked, so it can be counted.

In the live data, 0% of the values for the main metrics had to be filled. Each hourly run also downloads
the last 7 days again, so real data can replace filled values later.

## 3. What the data shows

![AQI over the year](reports/eda/aqi.png)

- AQI averages 87 and usually peaks around 9 am. The highest value was 390.
- AQI and weather: AQI tends to be higher when air pressure is high (correlation +0.40) and lower
  when the wind is stronger (−0.37). A likely reason is that still air keeps pollution near the ground.
- Temperature and UV follow a very regular daily pattern. The value at the same hour on the day
  before is already a very good guess.
- Rain is rare. Only 6.3% of the hours had rain, which makes it hard to predict.

![How the metrics relate to each other](reports/eda/correlation.png)

## 4. Features

The models use 73 features:

- Time: hour, day, month, weekend and season.
- Recent changes: how much a value changed in the last 1 and 3 hours.
- Averages: the mean of the last 6 and 24 hours, and how much the values varied.
- Yesterday: the value 24 hours earlier.

The target is the value 24 hours later. The same code creates the features for training and for live
forecasts, so both are calculated in the same way.

## 5. Models

I compared five types of model for every metric:

| Type | Model | Simple explanation |
|---|---|---|
| Baseline | Naive | Tomorrow will be the same as today at this hour |
| Statistical | SARIMAX | Uses past values and the daily pattern |
| Machine learning | Ridge regression | A simple linear model |
| Machine learning | Random Forest | Many decision trees combined |
| Deep learning | LSTM | A neural network that reads the last 24 hours |

The oldest 80% of the data is used for training and the newest 20% for testing. A 24-hour gap between
them stops information from the test period leaking into training.

### Results

The table shows the average error (RMSE) from the latest training run. Lower is better, and the best
score in each row is in bold.

| Metric | Naive | Ridge | Random Forest | LSTM | SARIMAX | Model in use |
|---|---|---|---|---|---|---|
| AQI | 26.87 | 26.89 | 26.96 | **24.49** | 27.23 | LSTM |
| Temperature (°C) | **1.393** | 1.458 | 1.428 | 1.402 | 2.697 | Naive |
| Rain (mm) | 0.054 | **0.040** | 0.051 | 0.048 | **0.040** | SARIMAX |
| Chance of rain | 0.130 | **0.102** | 0.106 | 0.111 | 0.130 | Ridge |
| Humidity (%) | **16.78** | 17.33 | 16.87 | 19.74 | 21.88 | LSTM |
| UV index | **0.170** | 0.220 | 0.195 | 0.229 | 0.610 | Naive |
| Wind speed (m/s) | 0.887 | **0.799** | 0.819 | 0.842 | 0.983 | Ridge |
| Wind direction (°) | 52.17 | **51.51** | 57.78 | 53.02 | 89.67 | Ridge |

The model in use can come from an earlier training run. It stays until a new model beats it on the same
test data, which is why humidity still uses an older LSTM.

What I learned:

- No single model is best for everything, so each metric uses its own model.
- Compared with the naive baseline, the best model lowered the test error by about 26% for rain amount,
  22% for chance of rain, 10% for wind speed and 9% for AQI.
- For temperature and UV the naive model won. These values change little from one day to the next.
- Rain is still difficult. The R² score is below zero, so the exact hour of rain cannot be trusted.

### Choosing which model to use

After each training run, the new models are tested against the current ones on the same data. A new model
replaces the current one only if its error is lower. In the first week 15 training runs produced 14 saved
versions. The last run found nothing better, so it kept version 14.

### Explaining the models

I used SHAP on the Random Forest models to see which features matter most.

- AQI: the season, the current AQI and the current PM2.5.
- Temperature: the current temperature and the temperature 24 hours earlier.
- Rain: changes in air pressure, how much the temperature varied during the day, and the wind.

The dashboard shows SHAP charts for every metric.

## 6. The agents

The agents are built with LangGraph and run one after another.

| Agent | What it does |
|---|---|
| Forecast Agent | Predicts the next 24 hours and saves 240 values per run |
| Alert Agent | Compares the forecast with 20 fixed safety rules and writes a warning |
| Weather Report Agent | Writes a short news-style report once a day, or when there is a new alert |
| Drift Agent | Checks whether the data or the model errors have changed, and can start retraining |

The AI does not decide whether there is danger. The fixed rules decide that, and the AI only writes
the message. This way, an AI mistake cannot create or hide an alert.

If the AI fails, the system tries again, then uses a second AI model, and finally uses a ready-made
text. Every call and every failure is saved.

## 7. Checking for drift

Drift means that the live data no longer looks like the training data, or that the model is making bigger
mistakes than before.

- Data drift: the last 7 days are compared with the same time of year in the training data, using a
  score called PSI.
- Model drift: the live error is compared with the error measured during training. If it is more than
  1.5 times larger, it counts as drift.

When drift is found, the agent saves it, sends a message if a webhook is set up, and starts a new training
run. It waits at least 12 hours before asking for another one.

## 8. First week of live results

| Agent | Result, 26 to 31 December |
|---|---|
| Forecast Agent | 21 runs, no errors |
| Alert Agent | 8 alerts. 5 of the 7 finished ones were correct (71%), and 6 of 8 hazard days had an alert (75%) |
| Weather Report Agent | 9 reports, all written by the AI |
| Drift Agent | 339 checks, 46 showed drift, 8 retrainings started |
| AI calls | 15 in the log, all successful, about 0.6 seconds each |

### Live forecasts compared with yesterday's value

I compared the first forecast made for each hour with what really happened, over 134 hours.

| Metric | Forecast error (RMSE) | Error if we repeat yesterday |
|---|---|---|
| AQI | 20.2 | 18.6 |
| Temperature (°C) | 1.92 | 1.85 |
| Humidity (%) | 11.0 | 6.4 |
| UV index | 0.135 | 0.133 |
| Wind speed (m/s) | 1.28 | 1.42 |

Only wind speed beat the simple method this week. Humidity was clearly worse. The week was much drier than
the same season in the training data (26% average humidity against 54%), and the Drift Agent reported
this. There was almost no rain, so rain could not be judged. The test results in section 5 cover a
longer period, but this week shows that the models still struggle with unusual weather.

## 9. Problems I faced and how they were solved

| Problem | Solution |
|---|---|
| The first agent run in the cloud stopped because of a Hopsworks storage error | The system now waits and tries again. Saving twice does not create duplicate rows |
| When Hopsworks was slow, a table looked empty | A timeout is now reported as an error, not as missing data |
| The dashboard crashed when there were no active alerts | It now handles empty tables, and I tested it with and without alerts |
| OpenWeather did not return older pollution data, and waiting for it took about 40 minutes | The system now stops asking after two failures. Open-Meteo covers the full year |
| AQICN returned a station in Delhi instead of Karachi | The project uses the University of Karachi station and rejects stations that are far away or out of date |
| Hopsworks could not save data from Windows | The jobs run on Linux through GitHub Actions |
| GitHub skips most scheduled jobs | In the first week the hourly job ran only 2 to 5 times a day. On 31 December I added a timer job that waits 58 minutes, starts the update and then starts itself again |
| The first AI models I chose were shut down by Groq | The project now uses `gpt-oss-120b`, with `gpt-oss-20b` as backup |
| Future hours from Open-Meteo appeared in the "observed" data | All data after the current hour is removed |
| Normal winter weather looked like drift | The data is now compared with the same season, not the whole year |
| The LSTM was weaker than the baseline at first | It now learns the change from the day before instead of the full value |

## 10. Limits and future work

- The system has one year of data. More years would help it learn the seasons better.
- The pollution data comes mostly from weather models, not from a sensor on the street.
- In the first week the usual gap between updates was 7 hours and the longest was 12.5 hours. The new timer
  job fixed this in its first test, where two updates started 58 minutes apart. It is still new, so it
  should be watched for longer.
- The humidity model needs work, because repeating yesterday's value was better in the first week.
- Rain needs better data, such as radar or satellite images.
- Alert quality is based on only 7 finished alerts, so it should be measured again after a few weeks.

## 11. Conclusion

AgentWeather collects data, trains and compares models, makes 24-hour forecasts and explains them with AI
agents, all automatically. The alerts worked well in the first week and the system noticed when the weather
became unusual. The main lesson was that a more complex model is not always better: for temperature and
UV, repeating yesterday's value was as good as anything else.

## 12. Testing

The project has 15 automated tests. They run on GitHub after every change and cover the AQI formula,
missing values, models, alerts, drift, agents and error handling. The [README](README.md) explains how to
set up and run the project.
