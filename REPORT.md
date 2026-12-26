# AgentWeather: Project Report

**City:** Karachi, Pakistan
**Forecast:** the next 24 hours, hour by hour
**Results date:** 26 December 2026

## 1. Introduction

The goal of this project is to predict the weather and air quality in Karachi one day ahead, and to
explain the forecast in words that anyone can understand.

The system predicts AQI, temperature, rain, humidity, UV index and wind. It runs in the cloud without
a server of its own. Scheduled jobs collect the data and train the models, and four AI agents turn the
forecasts into alerts and reports. A dashboard shows the results.

The results in this report come from the live system on its first day. It had one year of data in
Hopsworks, three training runs and three completed agent runs. The dashboard is at
[agentweather-khi.streamlit.app](https://agentweather-khi.streamlit.app). More detail is in
[agent_performance.md](reports/agent_performance.md) and the [data summary](reports/eda/summary.md).

## 2. Data

### Sources

| Source | What I use it for |
|---|---|
| Open-Meteo | Weather, particle pollution and UV index, for both past and new data |
| OpenWeather | Current weather as a backup, and pollution data |
| AQICN | AQI from the University of Karachi station, used only when the other pollution data is missing |

The past data covers 26 December 2025 to 26 December 2026, which is 8,768 hourly rows.

### Joining the sources

Each hour becomes one row.

- **Weather:** Open-Meteo is used first and OpenWeather fills the gaps. Open-Meteo gives free past
  data, so the models are trained and used on data from the same source.
- **Pollution:** PM2.5 and PM10 are averaged across the sources. AQI is then calculated with the US EPA
  formula, because each source has its own way of reporting AQI.
- **Chance of rain:** an hour counts as rainy if it has at least 0.1 mm of rain.
- **Wind direction:** this is stored as sine and cosine. Otherwise 359° and 0° would look far apart,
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

- **AQI** averages 87 and usually peaks around 9 am. The highest value was 390.
- **AQI and weather:** AQI tends to be higher when air pressure is high (correlation +0.41) and lower
  when the wind is stronger (−0.38). A likely reason is that still air keeps pollution near the ground.
- **Temperature and UV** follow a very regular daily pattern. The value at the same hour on the day
  before is already a very good guess.
- **Rain** is rare. Only 6.4% of the hours had rain, which makes it hard to predict.

![How the metrics relate to each other](reports/eda/correlation.png)

## 4. Features

The models use 73 features:

- **Time:** hour, day, month, weekend and season.
- **Recent changes:** how much a value changed in the last 1 and 3 hours.
- **Averages:** the mean of the last 6 and 24 hours, and how much the values varied.
- **Yesterday:** the value 24 hours earlier.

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

The table shows the average error (RMSE) from the latest training run. **Lower is better**, and the best
score in each row is in bold.

| Metric | Naive | Ridge | Random Forest | LSTM | SARIMAX | Model in use |
|---|---|---|---|---|---|---|
| AQI | 27.09 | 26.79 | 26.45 | **25.07** | 29.23 | LSTM |
| Temperature (°C) | 1.356 | 1.392 | 1.365 | **1.354** | 2.353 | LSTM |
| Rain (mm) | 0.054 | **0.041** | 0.051 | 0.051 | 0.044 | Ridge |
| Chance of rain | 0.131 | **0.102** | 0.107 | 0.110 | 0.169 | Ridge |
| Humidity (%) | 17.11 | 17.32 | 16.46 | **16.14** | 21.21 | LSTM |
| UV index | **0.173** | 0.226 | 0.206 | 0.205 | 0.586 | Naive |
| Wind speed (m/s) | 0.833 | **0.763** | 0.857 | 0.845 | 1.029 | Ridge |
| Wind direction (°) | 53.21 | **52.94** | 57.67 | 56.98 | 86.93 | Ridge |

What I learned:

- No single model is best for everything, so each metric uses its own model.
- The best model reduced the error compared with the naive baseline by 24% for rain amount, 22% for
  chance of rain, 8% for wind speed, 7% for AQI and 6% for humidity.
- **For UV, the simple naive model was the best, and for temperature it was almost as good as the LSTM.**
  These values change very little from one day to the next, so the bigger models did not help much.
- Rain is still difficult. The error is smaller than the baseline, but the R² score is below zero, so
  the exact hour of rain cannot be trusted.
- SARIMAX was the weakest model for most metrics.

### Choosing which model to use

After each training run, the new models are tested against the current ones on the same data. A new model
replaces the current one only if its error is lower. This happened on the first day: the second and third
training runs each improved four of the nine predicted values, so versions 2 and 3 were saved. The other
five kept their old models.

### Explaining the models

I used SHAP on the Random Forest models to see which features matter most.

- **AQI:** the season, the current AQI and the current PM2.5.
- **Temperature:** the current temperature and the temperature 24 hours earlier.
- **Rain:** how much temperature and humidity varied during the day, and wind speed.

The dashboard shows SHAP charts for every metric.

## 6. The agents

The agents are built with LangGraph and run one after another.

| Agent | What it does |
|---|---|
| Forecast Agent | Predicts the next 24 hours and saves 240 values per run |
| Alert Agent | Compares the forecast with 20 fixed safety rules and writes a warning |
| Weather Report Agent | Writes a short news-style report once a day, or when there is a new alert |
| Drift Agent | Checks whether the data or the model errors have changed, and can start retraining |

**The AI does not decide whether there is danger.** The fixed rules decide that, and the AI only writes
the message. This way, an AI mistake cannot create or hide an alert.

**If the AI fails,** the system tries again, then uses a second AI model, and finally uses a ready-made
text. Every call and every failure is saved.

## 7. Checking for drift

Drift means that the live data no longer looks like the training data, or that the model is making bigger
mistakes than before.

- **Data drift:** the last 7 days are compared with the same time of year in the training data, using a
  score called PSI.
- **Model drift:** the live error is compared with the error measured during training. If it is more than
  1.5 times larger, it counts as drift.

When drift is found, the agent saves it, sends a message if a webhook is set up, and starts a new training
run. It waits at least 12 hours before asking for another one.

## 8. How the agents performed

These are first-day results, so the numbers are still small.

- **Forecast Agent:** 3 completed runs with 240 forecasts each and no errors.
- **Alert Agent:** 2 alerts, one for AQI that is unhealthy for sensitive groups and one for very dry air.
  Precision could not be measured yet, because the alert periods had not ended. Recall was 0 out of 1.
  One day is too little to judge it.
- **Weather Report Agent:** 3 reports, all written by the AI.
- **Drift Agent:** 33 checks and 1 drift event. The live temperature error was 2.79 °C, about twice the
  1.35 °C measured in training. The agent started a retraining by itself, and this gave a new temperature
  model in version 3. The check used only 13 hours of data, so it may partly be chance.
- **AI calls:** 3 calls in the log, all successful, with a typical time of 0.6 seconds. The first agent run
  also used the AI, but it stopped before its log was saved (see section 9).

The dashboard updates these results as the system keeps running.

## 9. Problems I faced and how they were solved

| Problem | Solution |
|---|---|
| The first agent run in the cloud stopped because of a Hopsworks storage error | The system now waits and tries again. Saving twice does not create duplicate rows |
| When Hopsworks was slow, a table looked empty | A timeout is now reported as an error, not as missing data |
| The dashboard crashed when there were no active alerts | It now handles empty tables, and I tested it with and without alerts |
| OpenWeather did not return older pollution data, and waiting for it took about 40 minutes | The system now stops asking after two failures. Open-Meteo covers the full year |
| AQICN returned a station in Delhi instead of Karachi | The project uses the University of Karachi station and rejects stations that are far away or out of date |
| Hopsworks could not save data from Windows | The jobs run on Linux through GitHub Actions |
| GitHub ran only one scheduled hourly job in about 11 hours | The job is now scheduled twice an hour. GitHub still does not promise exact times |
| The first AI models I chose were shut down by Groq | The project now uses `gpt-oss-120b`, with `gpt-oss-20b` as backup |
| Future hours from Open-Meteo appeared in the "observed" data | All data after the current hour is removed |
| Normal winter weather looked like drift | The data is now compared with the same season, not the whole year |
| The LSTM was weaker than the baseline at first | It now learns the change from the day before instead of the full value |

## 10. Limits and future work

- The system has one year of data. More years would help it learn the seasons better.
- The pollution data comes mostly from weather models, not from a sensor on the street.
- Scheduled jobs on GitHub can be late, so an update may sometimes be missed.
- Rain needs better data, such as radar or satellite images.
- Alert quality should be measured again after a few weeks.

## 11. Conclusion

AgentWeather collects data, trains and compares models, makes 24-hour forecasts and explains them with AI
agents, all automatically. It also found a problem with its own temperature forecasts and retrained itself.
The biggest lesson was that a more complex model is not always better: for UV, the simplest method was
the best.

## 12. Testing

The project has 15 automated tests. They run on GitHub after every change and cover the AQI formula,
missing values, models, alerts, drift, agents and error handling. The [README](README.md) explains how to
set up and run the project.
