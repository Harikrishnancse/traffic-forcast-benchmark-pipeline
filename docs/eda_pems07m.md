# Exploratory data analysis of PEMS07M

PEMS07M follows a strong daily pattern, and that pattern alone is hard to beat. Forecasting each sensor's median training speed at the same time of day gives a Mean MAE of 4.158 mph on the benchmark's test windows, lower than all 15 model runs (best: 4.215 mph). This baseline should be reported next to the models.

Main findings:

- **Daily pattern:** the average speed falls from 66 mph overnight to 52 mph in the morning peak and 43 mph in the afternoon peak.
- **Filled-in data:** five of the 228 sensors repeat the previous week exactly on more than half of the days. Sensor 141 does so on every day.
- **Holiday in the training data:** Memorial Day (28 May 2012) had almost no congestion, and it is one of only four Mondays used for training.
- **Road graph:** connected sensors share more of their unusual behaviour than unconnected ones, but the effect fades after two or three connections.

Sensors are numbered from 0 to 227. The dates are reconstructed, because the file has no timestamps.

## 1. Data quality

![Flat or linear steps per sensor, longest constant stretch, and share by day](eda_pems07m/01_integrity.png)

| Check | Result |
| --- | --- |
| Size | 12,672 steps × 228 sensors, 44 weekdays from 1 May to 29 June 2012 |
| Missing values or zeros | None |
| Speed | 3.0 to 82.6 mph, median 64.1, mean 58.9 |
| Steps equal to the previous step | 7.1% |
| Flat or exactly linear steps | 9.5% |
| Longest constant stretch | 13.3 hours |
| Sensors with a constant stretch over 2 hours | 34 |

The file has no gaps, but some of its values are filled in rather than measured. Flat or linear steps can come from gap-filling or from steady traffic, so 9.5% is not a measure of filled-in data.

### Repeated weeks

Exact repeats are clearer evidence. Real traffic does not reproduce a whole day of 5-minute speeds, yet this happens in several sensors:

![Eight weeks overlaid for a normal sensor and for sensor 141, where all weeks are identical](eda_pems07m/11_repeated_weeks.png)

| Sensor | Days identical to the same weekday one week earlier (of 39) |
| --- | --- |
| 141 | 39 |
| 64 | 27 |
| 54 | 25 |
| 57 | 23 |
| 216 | 22 |
| 179 | 12 |
| 23 | 10 |
| 143 | 6 |
| 154, 168 | 1 each |

These days make up 1.9% of all sensor-days, so their effect on the overall metrics is small. Results for these individual sensors should not be interpreted.

## 2. Speed distribution

![Distribution of all speeds and of the mean, spread and minimum per sensor](eda_pems07m/02_distributions.png)

Most speeds lie near 65 mph, with a long tail of slow traffic. Sensors with a lower mean speed also vary more, because congestion causes both. This tail is why Mean RMSE and Mean MAE are much higher than the median error.

## 3. Daily and weekly pattern

![Average weekday profile, profile per weekday, and twelve single sensors](eda_pems07m/03_daily_profile.png)

| Period | Average speed over all sensors |
| --- | --- |
| Overnight (0–4 h) | 66.4 mph |
| Morning minimum, about 7:50 | 51.5 mph |
| Afternoon minimum, about 17:25 | 42.9 mph |

- **Weekdays differ mainly in the afternoon.** Mondays are fastest (60.7 mph on average, including Memorial Day) and Fridays slowest (57.9 mph). The Friday slowdown starts earlier.
- **Sensors differ widely.** Some stay above 60 mph all day, while others drop below 20 mph.

![Average speed by weekday and hour, and by hour and day](eda_pems07m/04_heatmaps.png)

### Unusual days

![Daily mean speed; Memorial Day stands out](eda_pems07m/05_daily_series.png)

Memorial Day averaged 68.2 mph, against 58.5 mph on the median day. This supports the reconstructed dates. The day lies in the training part, and the models receive no holiday feature.

## 4. How far ahead does the past help?

![Autocorrelation of the average speed, before and after removing the weekday profile](eda_pems07m/06_autocorrelation.png)

The average speed one weekday apart has a correlation of 0.88. For the median sensor, the usual speed at each weekday and time explains 74% of the variance. That share is slightly too high, because the profile is calculated from the same data.

What remains is the deviation from the usual pattern. Its correlation with its own past fades quickly:

| Time between the two values | Correlation, median sensor |
| --- | --- |
| 5 min | 0.94 |
| 15 min | 0.79 |
| 30 min | 0.61 |
| 1 h | 0.41 |
| 3 h | 0.15 |
| 24 h | 0.12 |

Recent traffic therefore helps a forecast for the first hour or so. Beyond about 3 hours, little is left except the daily pattern.

## 5. Congestion

![Share of congested sensors by hour, slowdown per sensor, and slowdown against free-flow speed](eda_pems07m/07_congestion.png)

A sensor counts as congested when its speed is below 60% of its own 95th percentile.

- Congestion affects 12.5% of all values and peaks at 46.9% at about 17:35.
- The typical slowdown is 12% from 6 to 9 h and 28% from 16 to 19 h.
- 92 of the 228 sensors slow by more than 40% in the afternoon.

## 6. Does the road graph carry information?

![Correlation of deviations for connected and all sensor pairs, and by number of connections apart](eda_pems07m/10_graph_information.png)

The graph has 832 connections, 7.3 per sensor on average. It is split into 11 separate parts, and 3 sensors have no connection.

After removing the usual pattern, connected sensors have an average correlation of 0.29 and unconnected ones 0.11. It falls to 0.18 at two connections apart and 0.14 at three. Many connected pairs still have a correlation near 0. They may be sensors on opposite sides of a road, but checking this needs the station file.

## 7. Simple baselines compared with the models

The daily pattern raises a question: how good is a forecast that uses nothing else? Five simple baselines were scored on the same 4,493 test windows and with the same formulas as the models. They use only the 22 training days, and "Previous day" only repeats its input.

![Mean MAE of five simple baselines and 15 model runs](eda_pems07m/12_simple_baselines.png)

| Forecast | Mean MAE | Median MAE | Mean RMSE | MAPE | MAE, 1 h ahead | MAE, 24 h ahead | MAE\_aggregated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Time of day, median** | **4.158** | **1.600** | 8.203 | 11.55% | 4.173 | **4.211** | 4.235 |
| Weekday × time, median | 4.198 | 1.700 | 8.067 | 11.32% | 4.231 | 4.226 | 4.242 |
| **Time of day, mean** | 4.257 | 1.836 | 7.677 | 12.16% | 4.275 | 4.308 | 4.325 |
| Weekday × time, mean | 4.411 | 1.925 | 7.946 | 12.01% | 4.444 | 4.438 | 4.447 |
| Previous day | 4.717 | 1.900 | 9.030 | 11.75% | 4.744 | 4.734 | 4.749 |
| OpenCity-plus, ICL rolling | 4.215 | 1.925 | **7.595** | **11.09%** | **3.743** | 4.384 | **3.897** |
| CustomGNN | 4.237 | 1.887 | 7.671 | 12.21% | 3.846 | 4.253 | 4.128 |
| PDFormer | 4.304 | 1.762 | 8.130 | 12.01% | 4.079 | 4.324 | 4.177 |
| OpenCity-plus, ICL static | 4.304 | 2.012 | 7.647 | 11.36% | 3.795 | 4.514 | 3.972 |

The best value in each column is bold.

- **The models win 1 hour ahead.** 11 of the 15 runs have a lower MAE there than the median baseline.
- **From 3 hours ahead, no model has a lower MAE than the median baseline** at any of the horizons compared (3, 6, 12 and 24 h). This matches section 4.
- **The models handle large errors better.** Three runs have a lower Mean RMSE than the best baseline: both ICL runs and CustomGNN. The margins are about 1% or less.
- **The median and the mean suit different metrics.** The median lowers MAE and the mean lowers RMSE, so both should be reported.
- **The weekday does not help here.** With 22 training days there are only four or five of each weekday, and one Monday is a holiday.

## What this means for the benchmark

1. **Add the time-of-day median and mean as baselines.** Without them, a Mean MAE of 4.2 to 4.5 mph looks better than it is.
2. **Report the 1-hour results prominently.** This is where the models add the most over the daily pattern.
3. **Check single-sensor results against the repeated-weeks list,** and state that the dataset contains filled-in values.
4. **Consider a holiday feature,** or leave Memorial Day out of training. Without it, the median baseline improves slightly, from 4.158 to 4.135 mph.

## Limits of this analysis

- Freeway comparisons and the sensor map (figures 08 and 09) were skipped, because the station file `PeMSD7_M_Station_Info_228.csv` is not available here. The same goes for road distances, which need `PeMSD7_W_228.csv`.
- The data has no weekends: Friday's last step is followed directly by Monday's first.
- The model results are single runs. Differences of a few hundredths of a mph may not be meaningful.

## Reproduce

```bash
python analysis/eda_pems07m.py --npz data/PEMS07M/PEMS07M.npz --adj data/PEMS07M/PEMS07M_rn_adj.npy --out docs/eda_pems07m
```

```bash
python analysis/eda_checks.py --out docs/eda_pems07m
```

The first script produces figures 01 to 10, the second the repeated weeks and the baselines. The [output folder](eda_pems07m/) also holds [all printed values](eda_pems07m/eda_summary.txt), [statistics per sensor](eda_pems07m/stats_table.csv), the [baseline results](eda_pems07m/baseline_results.csv) and the [model results](eda_pems07m/model_results.csv) used for the comparison.
