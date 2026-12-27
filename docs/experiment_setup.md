# Experiment setup

The benchmark forecasts the speed at 228 road sensors for the next 24 hours from the last 24 hours. The data is split by time only: the first 50% is for training, the next 10% for validation and the last 40% for testing, and every part contains all 228 sensors.

This page answers four questions about PEMS07M, the default dataset:

1. [What data does the benchmark expect?](#1-what-data-does-the-benchmark-expect)
2. [How is the data split?](#2-how-is-the-data-split)
3. [What does the model receive and predict?](#3-what-does-the-model-receive-and-predict)
4. [How are the metrics calculated?](#4-how-are-the-metrics-calculated)

![Pipeline from the data file through calendar features, time split, scaling and windows to the model, the forecast and the metrics](images/setup_pipeline.png)

The data charts use the real PEMS07M file. The charts with forecasts use a short trial run, STGCN trained for one epoch, so they show how the calculation works, not a benchmark result.

## 1. What data does the benchmark expect?

### Files

| File | Shape | Contents |
| --- | --- | --- |
| `data/PEMS07M/PEMS07M.npz`, key `data` | 12,672 × 228 | Speed in mph, one row per time step and one column per sensor |
| `data/PEMS07M/PEMS07M_rn_adj.npy` | 228 × 228 | Road graph: weights from 0 to 1, where a value above 0 means two sensors are connected |

![Heatmap of the speed at all 228 sensors over five weekdays, with the speed of one sensor drawn below it](images/setup_data.png)

Dark areas are slow traffic. They return at the same hours on most weekdays, and this daily pattern is what the models learn.

| Property | Value |
| --- | --- |
| Time step | 5 minutes, so 288 steps make one day |
| Length | 12,672 steps = 44 days |
| Days | Weekdays only, from Tuesday 1 May 2012. Friday is followed directly by Monday |
| Sensors | 228 |
| Speed range | 3.0 to 82.6 mph, mean 58.9 mph |
| Missing values | None in this file, but some values are filled in rather than measured ([details](eda_pems07m.md#repeated-weeks)). In other datasets, a 0 counts as missing |

### Input features

The file holds only the speed. The loader adds two calendar features, which gives a table of 12,672 × 228 × 3.

![Speed, time of day and day of week for one sensor over five weekdays](images/setup_features.png)

| Feature | Unit | Values | Used by |
| --- | --- | --- | --- |
| Speed | mph | 3.0 to 82.6 | All models |
| Time of day | Minutes | 5, 10, … 1,440 | OpenCity, OpenCity-ICL, CustomGNN |
| Day of week | Day number | 1 (Monday) to 5 (Friday) | OpenCity, OpenCity-ICL, CustomGNN |

Speed is the only value that is forecast. Public holidays are not marked.

### Pre-processing

1. **Add the calendar features** to every time step.
2. **Split by time** into training, validation and test parts.
3. **Scale the speed** for the models trained here: subtract the mean and divide by the standard deviation (SD).
4. **Cut windows** of 288 input steps and 288 forecast steps from each part.

```math
\text{scaled speed} = \frac{\text{speed} - 59.66}{13.15}
```

![Histogram of the training speeds before and after scaling; the shape stays the same](images/setup_scaling.png)

One mean and one SD are used for all sensors. Both come from the training part only, so nothing about the validation or test speeds reaches the model through the scaling. Forecasts are converted back to mph before the loss and the metrics are calculated.

| Models | Speed they receive |
| --- | --- |
| Trained models (STGCN, GWN, CustomGNN and others) | Scaled with the training mean and SD |
| OpenCity, OpenCity-ICL | Raw mph. OpenCity scales each window and sensor itself, using only its 288 input steps |
| Chronos | Raw mph, with 0 treated as missing |

No other cleaning takes place: no smoothing, no filling of gaps and no removal of outliers.

## 2. How is the data split?

The split is temporal, not spatial. Time is cut at two points, and all 228 sensors appear in all three parts.

![Heatmap of all sensors over 44 weekdays, cut at two points in time into train, validation and test](images/setup_split.png)

| Part | Share | Time steps | Days | Windows | Purpose |
| --- | --- | --- | --- | --- | --- |
| Train | 50% | 6,336 | 22.0 | 5,761 | Fit the model weights |
| Validation | 10% | 1,268 | 4.4 | 693 | Choose the best epoch and stop training |
| Test | 40% | 5,068 | 17.6 | 4,493 | Calculate the reported metrics |

- **Temporal:** training uses the oldest data and testing the newest, as in real use, where a model forecasts days it has not seen. The time steps are never shuffled between parts.
- **Not spatial:** no sensor is held back. The results show how well a model forecasts new days at known sensors. They do not show how it would perform on new roads.

### Windows in each part

A window is 288 input steps followed by 288 forecast steps, 576 steps in total. The next window starts one step, or 5 minutes, later. The number of windows in a part is:

```math
\text{windows} = \text{steps} - 288 - 288 + 1
```

![First and last window of the train, validation and test parts; no window crosses a boundary](images/setup_windows.png)

The split comes first and the windows are cut afterwards, so no window crosses a boundary. The first test window takes its input from the test part, and its first forecast is one day after the test part begins.

### How each part is used

- **Train:** windows are shuffled and grouped into batches of 64. The one window that does not fill a batch is dropped, so an epoch has 90 batches, or 5,760 windows.
- **Validation:** the weights with the lowest validation loss are kept. Training stops after 15 epochs without improvement, or after 30 epochs.
- **Test:** all 4,493 windows are used once, in time order.

Zero-shot models (OpenCity and Chronos) are not trained here and use only the test part. OpenCity-ICL keeps OpenCity's weights fixed, but takes past errors from the training part and chooses its settings on the validation part. Its rolling version also uses test values once they have been observed.

## 3. What does the model receive and predict?

The model receives the last 288 steps of all 228 sensors and returns the speed for the next 288 steps of all 228 sensors.

![Input speed of one sensor over 24 hours, then the forecast and the true speed over the next 24 hours](images/setup_model_io.png)

| | Shape of one batch | Contents |
| --- | --- | --- |
| Input | 64 × 288 × 228 × 1 or 3 | Windows × steps × sensors × features |
| Forecast | 64 × 288 × 228 × 1 | Windows × steps × sensors × speed |
| Target | 64 × 288 × 228 × 1 | True speed, used only for the loss and the metrics |

- **Speed only:** most models receive just the past speed.
- **Speed and calendar:** CustomGNN also uses the time of day and day of week of the last input step. OpenCity receives those of the input and the forecast steps. The date and time of the forecast steps are known in advance, so this reveals nothing about future speeds.
- **Road graph:** most graph models use the road graph file. AGCRN and MTGNN learn their own connections instead. STWA and Chronos do not use the graph.

The training loss is the mean absolute error in mph. STSGCN uses the Huber loss instead.

### How overlapping windows are aggregated

A new window starts every 5 minutes and each one forecasts 24 hours, so most moments in the test part are forecast 288 times. Aggregation averages those forecasts into one.

This small example with made-up speeds has three windows of three forecasts each:

![Overlapping forecasts of three windows averaged per time step and compared with the true speed; MAE_aggregated is 2.53 mph](images/aggregation.png)

The same step on real data, for one sensor and one moment. This moment was picked because its forecasts lie on both sides of the true speed:

![288 forecasts of one moment with their average and the true speed, and the number of forecasts available for each moment](images/setup_aggregation.png)

1. Collect all forecasts made for the same moment, from 5 minutes to 24 hours ahead.
2. Average them. The first and last moments of the test part have fewer than 288 forecasts; 4,206 of the 4,780 have all of them.
3. Compare the average with the true speed. Here the average is off by 2.8 mph, while the 288 single forecasts are off by 5.4 mph on average.

Aggregation happens after testing, in `analysis/compare.py`. The model never sees the averaged forecast, and the main metrics do not use it. [MAE\_aggregated explained](metrics.md#mae_aggregated-the-mae-of-the-averaged-forecast) compares it with Mean MAE.

## 4. How are the metrics calculated?

Testing gives one error for every window, step and sensor: 4,493 × 288 × 228 = 295,028,352 errors per model. Each metric summarises this block in a different direction.

![One block of errors summarised over everything, per step ahead, per window, and after averaging overlapping forecasts](images/setup_metrics.png)

| Metric | Calculation |
| --- | --- |
| Mean MAE | Mean of all absolute errors |
| Median MAE | Middle value of all absolute errors |
| Geometric MAE | Geometric mean of all absolute errors |
| Mean RMSE | Square root of the mean of all squared errors |
| Median RMSE, GM RMSE | One RMSE per window, then the median or geometric mean of the 4,493 values |
| MAPE | Mean of each absolute error divided by its true speed |
| MAE@12, @36, @72, @144, @288 | Mean absolute error at exactly 1, 3, 6, 12 and 24 hours ahead |
| MAE\_aggregated | Mean absolute error of the averaged forecasts, over 4,780 × 228 = 1,089,840 errors |

The small example again, with its nine errors. Each row gives the RMSE of a window, and each column the MAE at one step ahead:

![Nine absolute errors in a table, with the RMSE of each window and the MAE at each step](images/errors.png)

The metrics differ because the errors are unevenly spread. In the trial run, half of the errors are below 1.9 mph, while the mean is 4.4 mph:

![Histogram of the absolute errors of the trial run with the geometric, median and mean MAE and the RMSE marked](images/setup_error_distribution.png)

This chart uses every 10th test window of the trial run.

[How the metrics are calculated](metrics.md) works through every metric by hand and explains which one to report.

## Where this is in the code

| Step | Code |
| --- | --- |
| Load the data and add calendar features | `load_st_dataset` and `time_add` in `lib/data_process.py` |
| Split by time | `split_data_by_ratio` in `lib/data_process.py` |
| Scale | `normalize_dataset` in `lib/data_process.py` |
| Cut windows and batches | `TrafficDataset` in `lib/data_process.py` |
| Split shares, batch size, early stopping | `conf/general_conf/global_baselines.conf` |
| Window lengths | `conf/general_conf/pretrain.conf` |
| Train, test and save forecasts | `model/BasicTrainer.py` |
| Metrics and aggregation | `analysis/compare.py` |
