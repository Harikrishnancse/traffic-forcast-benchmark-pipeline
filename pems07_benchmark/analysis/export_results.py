"""Turn BasicTS's saved outputs into CSV files (all written to results/):

  predictions_<model>.csv        actual vs predicted for the selected windows x sensors, every forecast step (one file per model)
  predictions_all_models.csv     the same rows with one prediction column per model
  inputs_subset.csv              the model inputs (observed flow) of the selected windows and sensors
  window_errors.csv              MAE / RMSE / MAPE of every test window, per model
  training_log.csv               one row per epoch per model: train / val / test loss, MAE, RMSE, MAPE, lr, seconds
  run_details.csv                one row per model: settings, parameters, best epoch, timing, test windows
  horizon_metrics.csv            test MAE / RMSE / MAPE overall and at every reported horizon, per model
  selection.json                 which windows / sensors were exported

Run on its own (from pems07_benchmark/):   python analysis/export_results.py [--models ...] [--tag ...] [--out ...]
"""
import json

import numpy as np
import pandas as pd

from common import TimeAxis, choose_selection, cli, observed_inputs, open_results, parse_training_logs


def export_all(runs, cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    first = next(iter(runs.values()))
    arrays = {m: open_results(r) for m, r in runs.items()}
    n_windows = {m: a["targets"].shape[0] for m, a in arrays.items()}
    if len(set(n_windows.values())) > 1 or len({(r.L, r.O, r.eval_stride, r.dataset) for r in runs.values()}) > 1:
        print("WARNING: runs differ in window settings / test windows, so they are not directly comparable:", n_windows)
    windows, sensors = choose_selection(min(n_windows.values()), first.N, cfg)
    (out / "selection.json").write_text(json.dumps({"windows": windows, "sensors": sensors}, indent=2))
    axis = TimeAxis(first, cfg)

    # ---- predictions (selected windows x sensors) ----
    combined = None
    for m, a in arrays.items():
        rows = []
        for w in windows:
            times = axis.target_times(w)
            actual, pred = np.asarray(a["targets"][w][:, sensors]), np.asarray(a["prediction"][w][:, sensors])
            for j, s in enumerate(sensors):
                rows.append(pd.DataFrame({
                    "window": w, "window_start_time": axis.window_start(w), "step": np.arange(1, first.O + 1),
                    "time": times, "sensor": s, "actual": actual[:, j], "predicted": pred[:, j],
                    "abs_error": np.abs(actual[:, j] - pred[:, j])}))
        df = pd.concat(rows, ignore_index=True)
        df.to_csv(out / f"predictions_{m}.csv", index=False)
        slim = df[["window", "step", "time", "sensor", "actual", "predicted"]].rename(columns={"predicted": f"pred_{m}"})
        combined = slim if combined is None else combined.merge(slim.drop(columns="actual"), on=["window", "step", "time", "sensor"])
    combined.to_csv(out / "predictions_all_models.csv", index=False)

    inp = observed_inputs(first)
    pd.concat([pd.DataFrame({"window": w, "time": axis.input_times(w), "step": np.arange(1, first.L + 1), "sensor": s,
                             "flow": inp(w)[:, s]}) for w in windows for s in sensors],
              ignore_index=True).to_csv(out / "inputs_subset.csv", index=False)

    # ---- per-window errors (all test windows, streamed so large runs fit in memory) ----
    frames = []
    for m, a in arrays.items():
        null_val, n, chunk = runs[m].cfg.get("null_val", 0.0), a["targets"].shape[0], 128
        mae, rmse, mape = (np.zeros(n) for _ in range(3))
        for lo in range(0, n, chunk):
            t, p = np.asarray(a["targets"][lo:lo + chunk]), np.asarray(a["prediction"][lo:lo + chunk])
            mask = (t != null_val) & np.isfinite(t)
            cnt = np.maximum(mask.sum(axis=(1, 2)), 1)
            err = np.where(mask, p - t, 0.0)
            mae[lo:lo + chunk] = np.abs(err).sum(axis=(1, 2)) / cnt
            rmse[lo:lo + chunk] = np.sqrt((err ** 2).sum(axis=(1, 2)) / cnt)
            mape[lo:lo + chunk] = (np.abs(err) / np.where(mask, np.abs(t), 1.0)).sum(axis=(1, 2)) / cnt * 100
        frames.append(pd.DataFrame({"model": m, "window": np.arange(n), "start_time": [axis.window_start(w) for w in range(n)],
                                    "MAE": mae, "RMSE": rmse, "MAPE_pct": mape}))
    pd.concat(frames, ignore_index=True).to_csv(out / "window_errors.csv", index=False)

    # ---- training logs, run details, horizon metrics ----
    logs, details, horizons = [], [], []
    for m, r in runs.items():
        log = parse_training_logs(r)
        if len(log):
            logs.append(log.assign(model=m))
        best = log.loc[log["val_MAE"].idxmin()] if len(log) and "val_MAE" in log else None
        details.append({
            "model": m, "run_dir": str(r.path), "dataset": r.dataset, "input_len": r.L, "output_len": r.O,
            "train_stride": r.train_stride, "eval_stride": r.eval_stride, "test_windows": n_windows[m],
            "batch_size": r.cfg.get("train_batch_size"), "lr": r.cfg["optimizer_params"].get("lr"),
            "weight_decay": r.cfg["optimizer_params"].get("weight_decay"), "seed": r.cfg.get("seed"),
            "gpus": r.cfg.get("gpus"), "epochs_configured": r.cfg.get("num_epochs"), "epochs_run": len(log),
            "best_epoch": None if best is None else int(best["epoch"]),
            "best_val_MAE": None if best is None else best["val_MAE"],
            "train_seconds_total": log["train_time"].sum() if "train_time" in log else None,
            "train_seconds_per_epoch": log["train_time"].mean() if "train_time" in log else None,
            "parameters": count_parameters(r), "model_config": json.dumps(r.cfg["model_config"])})
        for scope, vals in r.metrics.items():
            horizons.append({"model": m, "horizon": "overall" if scope == "overall" else int(scope.split("_")[1]),
                             "MAE": vals["MAE"], "RMSE": vals["RMSE"], "MAPE_pct": vals["MAPE"] * 100})
    if logs:
        pd.concat(logs, ignore_index=True)[["model", *[c for c in logs[0].columns]]].to_csv(out / "training_log.csv", index=False)
    pd.DataFrame(details).to_csv(out / "run_details.csv", index=False)
    pd.DataFrame(horizons).to_csv(out / "horizon_metrics.csv", index=False)
    print("exported ->", out)


def count_parameters(run):
    try:
        import torch
        ckpts = sorted(run.path.glob("*_best_val_*.pt"))
        state = torch.load(ckpts[0], map_location="cpu", weights_only=False)
        state = state.get("model_state_dict", state)
        return int(sum(v.numel() for v in state.values() if hasattr(v, "numel")))
    except Exception as e:                                   # parameter count is informational only
        print(f"  (could not count parameters of {run.model}: {e})")
        return None


def main():
    cfg, out, runs = cli(__doc__)
    export_all(runs, cfg, out)


if __name__ == "__main__":
    main()
