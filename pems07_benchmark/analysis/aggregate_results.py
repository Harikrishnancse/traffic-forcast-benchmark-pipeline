"""Aggregate the exported CSVs into the final comparison (results/comparison.csv and results/comparison.md).

One row per model: test MAE / RMSE / MAPE, MAE at every reported horizon, spread of the per-window errors, parameters,
best epoch and time per epoch, plus an overall rank by MAE and a final row with the average over models.

Run on its own (needs the CSVs from export_results.py):   python analysis/aggregate_results.py [--out ...]
"""
import pandas as pd

from common import cli, model_sort_key


def aggregate(out):
    for f in ("horizon_metrics.csv", "run_details.csv", "window_errors.csv"):
        if not (out / f).exists():
            raise SystemExit(f"{out / f} is missing: run `python analysis/export_results.py` first")
    hz = pd.read_csv(out / "horizon_metrics.csv")
    details = pd.read_csv(out / "run_details.csv").set_index("model")
    overall = hz[hz.horizon == "overall"].set_index("model")[["MAE", "RMSE", "MAPE_pct"]]
    overall.columns = ["test_MAE", "test_RMSE", "test_MAPE_pct"]
    per_h = hz[hz.horizon != "overall"].assign(horizon=lambda d: d.horizon.astype(int)).pivot(index="model", columns="horizon", values="MAE")
    per_h.columns = [f"MAE@h{c}" for c in per_h.columns]
    win = pd.read_csv(out / "window_errors.csv").groupby("model")["MAE"].agg(window_MAE_median="median", window_MAE_std="std")

    table = overall.join(per_h).join(win).join(
        details[["parameters", "best_epoch", "epochs_run", "best_val_MAE", "train_seconds_per_epoch", "test_windows"]])
    table = table.loc[sorted(table.index, key=model_sort_key)]
    table["rank_by_MAE"] = table["test_MAE"].rank(method="min").astype(int)
    mean_row = table.drop(columns=["parameters", "best_epoch", "epochs_run", "test_windows", "rank_by_MAE"]).mean().rename("average_of_models")
    table = pd.concat([table, mean_row.to_frame().T])
    table.index.name = "model"
    table.round(4).to_csv(out / "comparison.csv")
    (out / "comparison.md").write_text(to_markdown(table))
    print(to_markdown(table))
    return table


INT_COLUMNS = {"parameters", "best_epoch", "epochs_run", "test_windows", "rank_by_MAE"}


def to_markdown(table):
    cols = ["model", *table.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for name, row in table.iterrows():
        cells = [name]
        for col, v in row.items():
            if pd.isna(v):
                cells.append("")
            elif col in INT_COLUMNS:
                cells.append(f"{int(v):,}")
            else:
                cells.append(f"{v:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    _, out, _ = cli(__doc__, need_runs=False)
    aggregate(out)


if __name__ == "__main__":
    main()
