# How the traffic benchmark calculates its metrics

Every model forecasts the next 24 hours from the last 24 hours, and a new forecast starts every 5 minutes. Mean MAE scores each of those forecasts separately and is the main number to report. MAE\_aggregated first averages all forecasts made for the same moment, so it is usually lower and answers a different question.

The sections below follow one small example by hand: one sensor, 8 time steps, 3 input steps and 3 forecast steps. Its speeds are made up. The benchmark’s own script, `analysis/compare.py`, gives the same results for it.

## Windows and steps

A window is one complete test case: a run of past values the model reads, followed by the future values it must forecast. A step is one 5-minute reading. After each window, the start moves forward by one step.

![Three windows sliding one step at a time over 8 time steps; step 6 is forecast three times](images/windows.png)

Window 1 reads steps 1 to 3 and forecasts steps 4 to 6. Window 2 starts one step later, so it reads steps 2 to 4 and forecasts steps 5 to 7. It reads the true value of step 4, which has been observed by then, not Window 1’s forecast of it.

The number of windows follows from the length of the test series:

```math
\text{windows} = \text{test steps} - \text{input steps} - \text{forecast steps} + 1 = 8 - 3 - 3 + 1 = 3
```

The windows overlap, so most time steps are forecast more than once. Step 6 is forecast 3 steps ahead by Window 1, 2 steps ahead by Window 2 and 1 step ahead by Window 3. The first 3 steps are only ever used as input.

## From forecasts to errors

Every forecast is compared with the true speed at its own time step, and the absolute difference is its error. Three windows with three forecasts each give nine errors.

![Table of the nine absolute errors, with the RMSE of each window and the MAE at each step](images/errors.png)

The same nine errors can be summarised in three directions:

- **Down a column:** all errors made the same number of steps ahead. Their mean is the MAE at that step. In the benchmark, MAE@12 is the column 12 steps, or 1 hour, ahead.
- **Along a row:** all errors of one window. Together they give that window’s RMSE.
- **Over the whole table:** all nine errors together. These give Mean, Median and Geometric MAE, Mean RMSE and MAPE.

In this example the error grows from 1.33 mph at 1 step ahead to 6.00 mph at 3 steps ahead. One overall average hides that, so the per-step values are saved as well.

## The metrics, worked by hand

All seven metrics below come from the same nine errors: 1, 2, 6, 1, 3, 4, 2, 1 and 8 mph.

| Metric | What it tells you | Calculation | Result |
| --- | --- | --- | --- |
| Mean MAE | Average size of an error | 28 ÷ 9 | 3.11 mph |
| Median MAE | Half of the errors are smaller than this | Middle of 1, 1, 1, 2, 2, 3, 4, 6, 8 | 2.00 mph |
| Geometric MAE | Typical error, with little pull from large ones | 9th root of the product, 2,304 | 2.36 mph |
| MAPE | Average error as a share of the true speed | Mean of each error ÷ its true speed | 6.57% |
| Mean RMSE | Error size with large errors weighted more | √(136 ÷ 9), where 136 is the sum of squared errors | 3.89 mph |
| Median RMSE | RMSE of the middle window | Middle of 2.94, 3.70, 4.80 | 3.70 mph |
| GM RMSE | Typical window RMSE | Cube root of 3.70 × 2.94 × 4.80 | 3.74 mph |

### Why the median is lower than the mean

Two errors, 6 and 8 mph, make up half of the total of 28. They raise the mean but barely move the median. The benchmark has the same shape: most errors are small, and a few large ones, mostly in slow traffic, raise the mean.

### Why Median RMSE uses windows

RMSE needs a group of errors: square them, average, take the root. For a single error, the root of its square is just the error itself. A median or geometric mean over single points would therefore repeat Median MAE and Geometric MAE. Instead, each window gets one RMSE, and the median and geometric mean are taken over the windows.

Window 1 has errors 1, 2 and 6:

```math
\text{RMSE}_1 = \sqrt{\frac{1^2 + 2^2 + 6^2}{3}} = \sqrt{13.67} = 3.70
```

### Two rules in the code

- **Missing values are skipped.** A true value of 0 means the sensor had no reading, so it is left out of every metric. MAPE also skips true values of 0.001 or less.
- **Tiny errors have a floor in Geometric MAE.** One error of exactly 0 would make the whole geometric mean 0. Errors too small for the saved forecasts to resolve, about 0.016 mph at 60 mph, count as that size.

## MAE\_aggregated: the MAE of the averaged forecast

MAE\_aggregated is the error of the average, not the average of the errors. All forecasts made for the same moment are first averaged into one forecast, and only that one is compared with the true speed.

### The order of the calculation is the difference

Mean MAE and MAE\_aggregated use the same forecasts and the same true speeds. They only swap two steps. At step 7 of the example, two windows forecast 44 and 39 mph, and the true speed is 40 mph:

![Mean MAE takes the errors 4 and 1 and averages them to 2.5 mph; MAE_aggregated averages the forecasts to 41.5 first and gets an error of 1.5 mph](images/aggregation_order.png)

| | First | Then | Step 7 |
| --- | --- | --- | --- |
| Mean MAE | Take the error of every forecast | Average the errors | 2.5 mph |
| MAE\_aggregated | Average the forecasts | Take the error of the average | 1.5 mph |

One forecast is 4 mph too high and the other 1 mph too low, so they partly cancel in the average. If both were too high, nothing would cancel: forecasts of 44 and 42 mph give 3 mph either way.

### The whole example

![Overlapping forecasts averaged per time step, then compared with the true speed: MAE_aggregated is 2.53 mph](images/aggregation.png)

1. Line up the forecasts by the time step they predict, whichever window made them.
2. Average each column. For step 6 this is (56 + 47 + 52) ÷ 3 = 51.7 mph.
3. Compare each average with the true speed, then take the mean of those errors: (1.0 + 0.5 + 1.7 + 1.5 + 8.0) ÷ 5 = 2.53 mph.

MAE\_aggregated is 2.53 mph here, against a Mean MAE of 3.11 mph. Step 8 has only one forecast, so its error stays at 8.0 mph.

### As formulas

For one sensor, let $\hat{y}_{w,t}$ be the forecast of window $w$ for moment $t$, $y_t$ the true speed and $n_t$ the number of windows that forecast moment $t$:

```math
\text{Mean MAE} = \frac{\sum_t \sum_w |\hat{y}_{w,t} - y_t|}{\sum_t n_t}
\qquad
\text{MAE aggregated} = \frac{1}{T} \sum_t \left| \frac{1}{n_t} \sum_w \hat{y}_{w,t} - y_t \right|
```

$T$ is the number of moments, 4,780 on PEMS07M. $n_t$ is 288 for 4,206 of them and smaller at the two ends of the test period. Both metrics are then averaged over the 228 sensors.

### Is it always lower than Mean MAE?

For a single moment it can never be higher, because the error of an average is at most the average of the errors. Over the whole test period it is usually lower, but this is not guaranteed. Mean MAE counts a moment once per forecast, so the first and last day count less. MAE\_aggregated counts every moment equally.

![Mean MAE and MAE_aggregated of 14 models and the time-of-day median baseline on PEMS07M](images/aggregation_models.png)

- **All 15 model runs have a lower MAE\_aggregated.** The chart leaves out Chronos-3 (7.74 and 7.07 mph) to keep the scale readable.
- **OpenCity-plus with static ICL gains 0.33 mph, CustomGNN only 0.11 mph.** A larger gain means the forecasts for the same moment differ more in the direction of their errors.
- **The time-of-day median baseline gets slightly worse, by 0.08 mph.** All its forecasts for a moment are identical, so nothing cancels. Only the different weighting of the first and last day remains. The baseline is described in the [data analysis](eda_pems07m.md#7-simple-baselines-compared-with-the-models).

### When to use it

MAE\_aggregated answers one question: how good is a single final forecast per moment, made by averaging every forecast of it?

It is not the accuracy of a forecast someone could use in advance. The average for a moment includes forecasts made 24 hours ahead and one made only 5 minutes ahead, so it is complete just 5 minutes before that moment. Use Mean MAE as the main result, and describe this one as "MAE of the averaged overlapping forecasts".

## The same calculation on PEMS07M

On PEMS07M, Mean MAE averages about 295 million errors per model, and MAE\_aggregated averages about 1.1 million. The test set is the last 40% of the data, 5,068 steps of 5 minutes, or about 17.6 days.

| Quantity | Example | PEMS07M |
| --- | --- | --- |
| Sensors | 1 | 228 |
| Input steps | 3 | 288 (24 h) |
| Forecast steps | 3 | 288 (24 h) |
| Test steps | 8 | 5,068 |
| Windows | 8 − 3 − 3 + 1 = 3 | 5,068 − 288 − 288 + 1 = 4,493 |
| Errors in Mean MAE | 3 × 3 × 1 = 9 | 4,493 × 288 × 228 = 295,028,352 |
| Forecasts per time step | 1 to 3 | 1 to 288 |
| Time steps after aggregation | 3 + 3 − 1 = 5 | 4,493 + 288 − 1 = 4,780 |
| Errors in MAE\_aggregated | 5 × 1 = 5 | 4,780 × 228 = 1,089,840 |

Neighbouring windows differ by only 5 minutes, so the 4,493 windows overlap heavily. They are not 4,493 independent tests.

## Which number to report

Report Mean MAE, Mean RMSE and MAPE as the main results, because they are the standard metrics and keep the large errors visible. The others add detail.

| Question | Metric to use |
| --- | --- |
| How accurate is one forecast, on average? | Mean MAE |
| Does the model make large mistakes? | Mean RMSE |
| How large is the error relative to the speed? | MAPE |
| How large is a typical error? | Median MAE, Geometric MAE |
| How accurate is a typical 24-hour window? | Median RMSE, GM RMSE |
| How accurate is it 1 hour ahead? | MAE@12 |
| How good is the average of all overlapping forecasts? | MAE\_aggregated |

Three comparisons to avoid:

- **Median MAE with Median RMSE.** The first is over single points, the second over whole windows.
- **MAE\_aggregated with Mean MAE from another paper.** Aggregation mixes forecasts made 5 minutes ahead with ones made 24 hours ahead, so it is not the accuracy of any single forecast.
- **A median of one model with a mean of another.** Compare each metric only with itself.

### Effect on the model ranking

The order of the models depends on the metric. On PEMS07M, OpenCity-plus with static ICL is behind CustomGNN on Mean MAE but ahead on MAE\_aggregated.

| Model | Mean MAE (mph) | MAE\_aggregated (mph) | Drop (mph) |
| --- | --- | --- | --- |
| CustomGNN | 4.237 | 4.128 | 0.109 |
| PDFormer | 4.304 | 4.177 | 0.127 |
| OpenCity-plus, ICL static | 4.304 | 3.972 | 0.332 |
| OpenCity-plus, zero-shot | 4.496 | 4.237 | 0.259 |

A larger drop means more of the model’s errors cancel between forecasts with different start times.

## Where to find the numbers

`analysis/compare.py` calculates every metric from the saved forecasts, so no model has to run again. The files are in `results/PEMS07M/`.

| File | Contents |
| --- | --- |
| `<run>/predictions.npy` | Every forecast: 4,493 windows × 288 steps × 228 sensors |
| `test_targets/` | The true values for those windows, shared by all runs |
| `summary.csv` | One row per model: all metrics, overall and at 1, 3, 6, 12 and 24 hours |
| `per_horizon.csv` | MAE, RMSE, MAPE, median and geometric MAE at each of the 288 steps |
| `<run>/aggregated_prediction.npy` | The averaged forecast: 4,780 steps × 228 sensors |

The printed table and `summary.csv` use different names for the same values:

| Printed table | Column in summary.csv |
| --- | --- |
| Mean MAE | `MAE_avg` |
| Median MAE | `MedAE_avg` |
| Geometric MAE | `GMAE_avg` |
| Mean RMSE | `RMSE_avg` |
| Median RMSE | `RMSE_window_median` |
| GM RMSE | `RMSE_window_gmean` |
| MAPE | `MAPE_avg` (a fraction; the printed table shows %) |
| MAE\_aggregated | `MAE_aggregated` |
