"""Figures (PNG, written to results/figures/). Reads the CSVs / saved arrays produced by export_results.py.

  forecast_window<W>.png        observed input + actual future + every model's forecast, one panel per sensor
  training_curves.png           validation and training MAE per epoch
  metrics_comparison.png        test MAE / RMSE / MAPE per model
  horizon_mae.png               test MAE against forecast horizon
  window_error_over_time.png    MAE of every test window along the test period

Run on its own (needs the CSVs from export_results.py):   python analysis/plot_results.py [--models ...] [--tag ...] [--out ...]
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import TimeAxis, cli, model_color, observed_inputs, open_results  # noqa: E402

INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
DASHES = ["-", (0, (5, 2)), (0, (1, 1.6)), (0, (5, 2, 1, 2)), (0, (3, 1, 1, 1)), (0, (7, 2))]   # secondary encoding besides colour

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 110,
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.5, "legend.frameon": False, "axes.titlesize": 10, "axes.titleweight": "regular",
})


def style_of(models):
    return {m: DASHES[i % len(DASHES)] for i, m in enumerate(models)}


def plot_all(runs, cfg, out):
    for f in ("selection.json", "training_log.csv", "horizon_metrics.csv", "window_errors.csv"):
        if not (out / f).exists():
            raise SystemExit(f"{out / f} is missing: run `python analysis/export_results.py` first")
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    models = list(runs)
    first = runs[models[0]]
    axis = TimeAxis(first, cfg)
    forecast_figures(runs, cfg, out, fig_dir, axis)
    training_curves(out, fig_dir, models)
    metrics_comparison(out, fig_dir, models)
    horizon_mae(out, fig_dir, models, axis.freq)
    window_error_over_time(out, fig_dir, models)
    print("figures ->", fig_dir)


def forecast_figures(runs, cfg, out, fig_dir, axis):
    sel = json.loads((out / "selection.json").read_text())
    a = cfg["analysis"]
    windows, sensors = sel["windows"][: a["plot_windows"]], sel["sensors"][: a["plot_sensors"]]
    arrays = {m: open_results(r) for m, r in runs.items()}
    first = next(iter(runs.values()))
    ctx = min(a["plot_context_steps"], first.L)
    styles, models = style_of(list(runs)), list(runs)
    observed = observed_inputs(first)
    cols = 2 if len(sensors) > 1 else 1
    rows = int(np.ceil(len(sensors) / cols))
    for w in windows:
        fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 2.7 * rows + 0.8), squeeze=False, sharex=False)
        t_in, t_out = axis.input_times(w)[-ctx:], axis.target_times(w)
        for ax, s in zip(axes.flat, sensors):
            ax.plot(t_in, observed(w)[-ctx:, s], color=INK_2, lw=1.1)
            ax.plot(t_out, np.asarray(arrays[models[0]]["targets"][w][:, s]), color=INK, lw=1.8)
            for m in models:
                ax.plot(t_out, np.asarray(arrays[m]["prediction"][w][:, s]), color=model_color(m), ls=styles[m], lw=1.4)
            ax.axvline(t_out[0], color=INK_2, lw=0.8, ls=":")
            ax.set_title(f"sensor {s}", loc="left")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
            ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))
            ax.set_ylabel("flow (vehicles / 5 min)" if axis.freq == 5 else "flow")
        for ax in list(axes.flat)[len(sensors):]:
            ax.axis("off")
        handles = [plt.Line2D([], [], color=INK_2, lw=1.1), plt.Line2D([], [], color=INK, lw=1.8)] + \
                  [plt.Line2D([], [], color=model_color(m), ls=styles[m], lw=1.6) for m in models]
        fig.suptitle(f"Test window {w}: input, actual future and forecasts (dotted line = forecast start)", y=0.995, fontsize=10.5, x=0.01, ha="left")
        fig.legend(handles, ["input (observed)", "actual"] + models, loc="upper left", bbox_to_anchor=(0.005, 0.945),
                   ncol=len(models) + 2, fontsize=8.5)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(fig_dir / f"forecast_window{w}.png", dpi=150)
        plt.close(fig)


def training_curves(out, fig_dir, models):
    log = pd.read_csv(out / "training_log.csv")
    styles = style_of(models)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col, title in zip(axes, ["val_MAE", "train_MAE"], ["Validation MAE", "Training MAE"]):
        for m in models:
            d = log[log.model == m]
            if col in d:
                ax.plot(d.epoch, d[col], color=model_color(m), ls=styles[m], marker="o", ms=3.5, label=m)
        ax.set_title(title, loc="left"); ax.set_xlabel("epoch"); ax.set_ylabel("MAE (vehicles / 5 min)")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def metrics_comparison(out, fig_dir, models):
    hz = pd.read_csv(out / "horizon_metrics.csv")
    ov = hz[hz.horizon == "overall"].set_index("model").loc[models]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, col, title in zip(axes, ["MAE", "RMSE", "MAPE_pct"], ["Test MAE", "Test RMSE", "Test MAPE (%)"]):
        vals = ov[col].to_numpy()
        bars = ax.bar(range(len(models)), vals, color=[model_color(m) for m in models], width=0.6, edgecolor="white", linewidth=1.5)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], fontsize=8, color=INK, padding=2)
        ax.set_xticks(range(len(models)), models, rotation=20 if len(models) > 4 else 0)
        ax.set_title(title, loc="left"); ax.grid(axis="x", visible=False)
        ax.set_ylim(0, vals.max() * 1.15)
    fig.tight_layout()
    fig.savefig(fig_dir / "metrics_comparison.png", dpi=150)
    plt.close(fig)


def horizon_mae(out, fig_dir, models, freq):
    hz = pd.read_csv(out / "horizon_metrics.csv")
    hz = hz[hz.horizon != "overall"].assign(horizon=lambda d: d.horizon.astype(int))
    styles = style_of(models)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for m in models:
        d = hz[hz.model == m].sort_values("horizon")
        ax.plot(d.horizon * freq / 60, d.MAE, color=model_color(m), ls=styles[m], marker="o", ms=5, label=m)
    ax.set_xlabel("forecast horizon (hours ahead)"); ax.set_ylabel("test MAE (vehicles / 5 min)")
    ax.set_title("Test MAE by forecast horizon", loc="left")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "horizon_mae.png", dpi=150)
    plt.close(fig)


def window_error_over_time(out, fig_dir, models):
    we = pd.read_csv(out / "window_errors.csv", parse_dates=["start_time"])
    styles = style_of(models)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for m in models:
        d = we[we.model == m]
        ax.plot(d.start_time, d.MAE, color=model_color(m), ls=styles[m], lw=1.1, label=m)
    ax.set_ylabel("window MAE (vehicles / 5 min)"); ax.set_title("Error of each test window (by window start time)", loc="left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(fontsize=8.5, ncol=len(models))
    fig.tight_layout()
    fig.savefig(fig_dir / "window_error_over_time.png", dpi=150)
    plt.close(fig)


def main():
    cfg, out, runs = cli(__doc__)
    plot_all(runs, cfg, out)


if __name__ == "__main__":
    main()
