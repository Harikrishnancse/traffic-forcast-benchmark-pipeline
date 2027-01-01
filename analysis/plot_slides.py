"""Plots of the benchmark slides: speed distribution, daily pattern, model groups, and MAE by sensor and by time.

Usage (from the repo root):
  python analysis/plot_slides.py                                         # PEMS07M, every run with saved predictions
  python analysis/plot_slides.py --runs CustomGNN PDFormer               # only these runs (at most 3)
  python analysis/plot_slides.py --dataset ECity_speed --summary results/ECity_speed/summary.csv

Reads  data/<DATASET>/<DATASET>.npz, results/<DATASET>/<run>/predictions.npy and, for the group plot, --summary
       (default: results/<DATASET>/summary.csv; for PEMS07M docs/eda_pems07m/model_results.csv, the 15 GPU runs).
Writes to --out (default results/<DATASET>/slides/):
  distribution.png   share of values per 5-wide speed bin
  daily_pattern.png  average speed of all sensors by time of day
  model_groups.png   best model and average Mean MAE of each model group
  mae_by_sensor.png  number of sensors per MAE bin, and the 8 sensors with the highest MAE
  mae_by_time.png    MAE by hour of day, and by day and hour for the first run
  mae_by_sensor.csv  MAE of every sensor, per forecast

MAE by sensor and by time use all test windows and all 288 steps, so their weighted average is the Mean MAE. The grey
baseline is each sensor's median training speed at that time of day (ECity: separately for the two faster days).
"""
import argparse
import csv
import datetime
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from compare import REPO, targets_path

H = 288
GREY, COLORS, INK = "#A9AFB5", ["#2A78D6", "#EB6834", "#1BAF7A"], "#1F1F1F"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f3f8fd", "#86b6ef", "#2a78d6", "#0d366b"])
UNIT = {"PEMS07M": "mph"}                      # the ECity source does not state its unit
FASTER_DAYS = {"ECity_speed": (2, 3)}          # days of each 7-day week, counted from 0, that are clearly faster
# grouped by what sets the influence between sensors: fixed road graph, learned graph weights, attention, or pre-training
GROUPS = [("GCN", ["STGCN", "TGCN", "ASTGCN", "STSGCN", "CustomGCN"]),
          ("GNN", ["AGCRN", "MTGNN", "MSDR", "GWN", "CustomGNN"]),
          ("Transformer", ["PDFormer", "STWA"]),
          ("Foundation\n(zero-shot)", ["OpenCity-plus-zeroshot", "Chronos3-base-zeroshot"]),
          ("Foundation\n+ ICL", ["OpenCity-plus-ICL-static", "OpenCity-plus-ICL-rolling"])]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#C8C8C8",
                     "axes.titleweight": "bold", "axes.titlesize": 13, "axes.axisbelow": True, "legend.frameon": False})


def day_labels(dataset, days):
    if dataset != "PEMS07M":
        return [f"Day {d + 1}" for d in days]
    d, dates = datetime.date(2012, 5, 1), []   # weekdays only, reconstructed: the file has no timestamps
    while len(dates) <= max(days):
        if d.weekday() < 5:
            dates.append(d)
        d += datetime.timedelta(1)
    return [f"{dates[i]:%a %d %b}" for i in days]


def run_errors(run_dir, true):
    """Mean absolute error of all forecasts made for each moment and sensor, [windows + 287, sensors]."""
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    pred = np.load(os.path.join(run_dir, "predictions.npy"), mmap_mode="r")
    targ = np.load(targets_path(run_dir, meta), mmap_mode="r")
    if pred.shape[0] + pred.shape[1] - 1 != len(true) or not np.allclose(targ[::500, 0], true[:len(targ)][::500], atol=.05):
        raise SystemExit(f"{run_dir}: test windows do not match the last 40% of the data file")
    total = np.zeros_like(true)
    for s in range(0, len(pred), 128):
        err = np.abs(np.asarray(pred[s:s + 128], "float32") - np.asarray(targ[s:s + 128], "float32"))
        for i, e in enumerate(err):
            total[s + i:s + i + pred.shape[1]] += e
    return meta["run_name"], total


def finish(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=200)
    plt.close(fig)
    print("wrote", os.path.join(out, name))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="PEMS07M")
    ap.add_argument("--runs", nargs="+", help="run names to plot by sensor and time (default: all with predictions, at most 3)")
    ap.add_argument("--summary", help="CSV with the columns run and MAE_avg for the group plot")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = os.path.join(REPO, "results", a.dataset)
    out = a.out or os.path.join(res, "slides")
    os.makedirs(out, exist_ok=True)
    unit = UNIT.get(a.dataset, "unit not documented")

    X = np.load(os.path.join(REPO, "data", a.dataset, a.dataset + ".npz"))["data"].astype("float64")
    T, N = X.shape
    day, tod = np.arange(T) // H, np.arange(T) % H
    faster = np.isin(day % 7, FASTER_DAYS.get(a.dataset, ()))

    # ---------------- data ----------------
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(X.ravel(), bins=np.arange(0, X.max() + 5, 5), weights=np.full(X.size, 100 / X.size), color=COLORS[0], rwidth=.92)
    ax.set(xlabel=f"Speed ({unit})", ylabel="Share of values (%)", title=a.dataset)
    ax.grid(axis="y", color="#E6E6E6")
    finish(fig, out, "distribution.png")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    lines = [("5 normal days", ~faster), ("2 faster days, likely the weekend", faster)] if faster.any() else [("Average day", ~faster)]
    for (label, keep), color in zip(lines, COLORS):
        ax.plot(np.arange(H) / 12, X[keep].reshape(-1, H, N).mean((0, 2)), color=color, lw=2.2, label=label)
    ax.set(xlabel="Hour of day", ylabel=f"Speed ({unit})", title=a.dataset, xticks=range(0, 25, 3))
    ax.grid(axis="y", color="#E6E6E6")
    if faster.any():
        ax.legend()
    finish(fig, out, "daily_pattern.png")

    # ---------------- model groups ----------------
    summary = a.summary or os.path.join(REPO, "docs/eda_pems07m/model_results.csv" if a.dataset == "PEMS07M" else f"results/{a.dataset}/summary.csv")
    if os.path.isfile(summary):
        mae = {r["run"]: float(r["MAE_avg"]) for r in csv.DictReader(open(summary))}
        found = [(g, [mae[m] for m in names if m in mae]) for g, names in GROUPS]
        found = [(g, v) for g, v in found if v]
        fig, ax = plt.subplots(figsize=(8, 4))
        for k, (label, f, color) in enumerate((("Best model", min, COLORS[0]), ("Group average", np.mean, GREY))):
            bars = ax.bar(np.arange(len(found)) + (k - .5) * .38, [f(v) for _, v in found], .36, color=color, label=label)
            ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
        ax.set_xticks(range(len(found)), [g for g, _ in found])
        ax.set(ylabel=f"Mean MAE ({unit})", title=f"{a.dataset}: Mean MAE by model group")
        ax.legend(ncols=2, loc="upper left", bbox_to_anchor=(0, -.18))
        finish(fig, out, "model_groups.png")
    else:
        print(f"no {summary}: model_groups.png skipped")

    # ---------------- MAE by sensor and by time ----------------
    n_test, n_train = int(T * .4), T - int(T * .5)               # same rounding as lib/data_process.split_data_by_ratio
    when = np.arange(T - n_test + H, T)                           # moments that are forecast
    true, q = X[when], np.arange(1, len(when) + 1)
    weight = np.minimum(np.minimum(q, H), len(when) + 1 - q)[:, None].astype(float)   # windows that forecast each moment
    kind = faster * H + tod
    median = np.zeros((2 * H, N))
    for k in np.unique(kind[:n_train]):
        median[k] = np.median(X[:n_train][kind[:n_train] == k], axis=0)
    total = [("Daily-pattern baseline", np.abs(median[kind[when]] - true) * weight)]
    dirs = [os.path.join(res, r) for r in a.runs] if a.runs else sorted(os.path.dirname(p) for p in glob.glob(os.path.join(res, "*", "predictions.npy")))
    if a.runs and len(dirs) > 3:
        ap.error("--runs takes at most 3 runs")
    if len(dirs) > 3:
        print(f"{len(dirs)} runs found, using the first 3; choose others with --runs")
    total += [run_errors(d, true) for d in dirs[:3]]
    colors = [GREY] + COLORS

    sensor = {n: e.sum(0) / weight.sum() for n, e in total}
    hours = tod[when] // 12
    hourly = {n: [e[hours == h].sum() / (weight[hours == h].sum() * N) for h in range(24)] for n, e in total}
    for n, v in sensor.items():
        print(f"{n:32s} Mean MAE {v.mean():.3f}   sensors: median {np.median(v):.2f}, highest {v.max():.2f} (sensor {v.argmax()})")
    with open(os.path.join(out, "mae_by_sensor.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sensor", *sensor])
        w.writerows([i, *(f"{v[i]:.4f}" for v in sensor.values())] for i in range(N))

    rank = np.mean([sensor[n] for n, _ in (total[1:] or total)], axis=0)
    worst = np.argsort(-rank)[:8]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    edges = np.arange(0, np.ceil(max(v.max() for v in sensor.values())) + 1)
    width = .84 / len(total)
    for k, ((n, _), color) in enumerate(zip(total, colors)):
        shift = (k - (len(total) - 1) / 2) * width
        ax[0].bar(edges[:-1] + .5 + shift, np.histogram(sensor[n], edges)[0], width * .94, color=color, label=n)
        ax[1].bar(np.arange(8) + shift, sensor[n][worst], width * .94, color=color)
    ax[0].set(xlabel=f"MAE of the sensor ({unit})", ylabel="Sensors (count)", title="Sensors by MAE", xticks=edges)
    ax[1].set(xlabel="Sensor number", ylabel=f"MAE ({unit})", title="The 8 sensors with the highest MAE")
    ax[1].set_xticks(range(8), worst)
    ax[0].legend()
    for x in ax:
        x.grid(axis="y", color="#E6E6E6")
    finish(fig, out, "mae_by_sensor.png")

    days = np.unique(day[when])
    name, err = total[1] if len(total) > 1 else total[0]
    heat = np.full((len(days), 24), np.nan)                       # hours that are never forecast stay blank
    for i, d in enumerate(days):
        for h in range(24):
            keep = (day[when] == d) & (hours == h)
            if keep.any():
                heat[i, h] = err[keep].sum() / (weight[keep].sum() * N)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for (n, _), color in zip(total, colors):
        ax[0].plot(range(24), hourly[n], color=color, lw=2.2, label=n)
    ax[0].set(xlabel="Hour of day", ylabel=f"MAE ({unit})", title="MAE by hour of day", ylim=(0, None), xticks=range(0, 24, 3))
    ax[0].grid(axis="y", color="#E6E6E6")
    ax[0].legend()
    im = ax[1].imshow(heat, aspect="auto", cmap=BLUES, vmin=0)
    ax[1].set_yticks(range(len(days)), day_labels(a.dataset, days), fontsize=9)
    ax[1].set(xlabel="Hour of day", title=f"{name}: MAE by day and hour", xticks=range(0, 24, 3))
    ax[1].spines[:].set_visible(False)
    ax[1].tick_params(length=0)
    fig.colorbar(im, ax=ax[1], pad=.02, label=f"MAE ({unit})").outline.set_visible(False)
    finish(fig, out, "mae_by_time.png")


if __name__ == "__main__":
    main()
