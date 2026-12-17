"""Shared helpers for the analysis scripts: find the finished runs, read their saved outputs and logs."""
import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent          # pems07_benchmark/
sys.path.insert(0, str(ROOT))
from bench_config import load_config  # noqa: E402

# One colour per model (entity), never reassigned by rank. Models added later take the next free colour.
MODEL_COLORS = {"simplegcn": "#257de0", "stid": "#f47230", "stgcn": "#00b894", "agcrn": "#f2a600",
                "dcrnn": "#ee7fac", "mtgnn": "#008a17"}
SPARE_COLORS = ["#6a4ce2", "#ec4647"]
MODEL_ORDER = list(MODEL_COLORS)


def model_color(model):
    if model not in MODEL_COLORS:
        MODEL_COLORS[model] = SPARE_COLORS[(len(MODEL_COLORS) - len(MODEL_ORDER)) % len(SPARE_COLORS)]
    return MODEL_COLORS[model]


def model_sort_key(model):
    return (MODEL_ORDER.index(model) if model in MODEL_ORDER else len(MODEL_ORDER), model)


@dataclass
class Run:
    model: str
    path: Path
    cfg: dict
    metrics: dict

    @property
    def dataset(self): return self.cfg["dataset_name"]
    @property
    def L(self): return self.cfg["dataset_params"]["input_len"]
    @property
    def O(self): return self.cfg["dataset_params"]["output_len"]
    @property
    def N(self): return self.cfg["model_config"]["num_features"]
    @property
    def train_stride(self): return self.cfg["dataset_params"].get("train_stride", 1)
    @property
    def eval_stride(self): return self.cfg["dataset_params"].get("eval_stride", 1)
    @property
    def logs(self): return sorted(self.path.glob("training_log_*.log"))


def find_runs(models=None, tag="", dataset=None, ckpt_root=None):
    """Latest finished run (one with test_metrics.json) of every model, optionally restricted to a --tag / dataset.
    Checkpoint folders are named checkpoints/<model>[_<tag>]/<dataset>_<epochs>_<in>_<out>/<hash>/."""
    ckpt_root = Path(ckpt_root or ROOT / "checkpoints")
    runs = {}
    for model_dir in sorted(ckpt_root.glob("*")):
        model, _, run_tag = model_dir.name.partition("_")
        if run_tag != tag or (models and model not in models):
            continue
        done = [p.parent for p in model_dir.glob("*/*/test_metrics.json")]
        if dataset:
            done = [p for p in done if p.parent.name.startswith(dataset + "_")]
        if not done:
            continue
        path = max(done, key=lambda p: (p / "test_metrics.json").stat().st_mtime)
        runs[model] = Run(model, path, json.loads((path / "cfg.json").read_text()),
                          json.loads((path / "test_metrics.json").read_text()))
    return dict(sorted(runs.items(), key=lambda kv: model_sort_key(kv[0])))


def open_results(run):
    """Memory-map BasicTS's saved test_results/{inputs,prediction,targets}.npy (raw float32, no header), original units."""
    d = run.path / "test_results"
    if not d.exists():
        raise SystemExit(f"{run.model}: {d} does not exist (the run needs save_results=True)")
    n = (d / "targets.npy").stat().st_size // (4 * run.O * run.N)
    shapes = {"inputs": run.L, "prediction": run.O, "targets": run.O}
    out = {}
    for name, length in shapes.items():
        f = d / f"{name}.npy"
        if f.stat().st_size != 4 * n * length * run.N:
            raise SystemExit(f"{f}: size does not match {n} windows x {length} steps x {run.N} sensors (float32)")
        out[name] = np.memmap(f, dtype="float32", mode="r", shape=(n, length, run.N))
    return out


def observed_inputs(run):
    """Function w -> the observed input window [L, N] in original units, read from datasets/<name>/test_data.npy.
    (BasicTS's saved inputs.npy is z-scored, so it is not used for exports or plots.)"""
    series = np.load(ROOT / "datasets" / run.dataset / "test_data.npy", mmap_mode="r")
    return lambda w: np.asarray(series[w * run.eval_stride: w * run.eval_stride + run.L])


class TimeAxis:
    """Maps test-window numbers to real timestamps (the raw series starts at analysis.start_time)."""

    def __init__(self, run, cfg):
        meta = json.loads((ROOT / "datasets" / run.dataset / "meta.json").read_text())
        T, ratio = meta["num_time_steps"], meta["regular_settings"]["train_val_test_ratio"]
        self.test_start = int(T * ratio[0]) + int(T * ratio[1])
        self.freq = int(meta["frequency (minutes)"])
        self.t0 = pd.Timestamp(cfg["analysis"]["start_time"])
        self.L, self.O, self.stride = run.L, run.O, run.eval_stride

    def at(self, step_index):
        return self.t0 + pd.Timedelta(minutes=self.freq * int(step_index))

    def window_start(self, w):                        # first input step of window w
        return self.at(self.test_start + w * self.stride)

    def input_times(self, w):
        s = self.test_start + w * self.stride
        return [self.at(s + i) for i in range(self.L)]

    def target_times(self, w):
        s = self.test_start + w * self.stride + self.L
        return [self.at(s + i) for i in range(self.O)]


def choose_selection(n_windows, n_sensors_total, cfg):
    a = cfg["analysis"]
    if a["window_indices"]:
        windows = [int(w) for w in a["window_indices"] if 0 <= int(w) < n_windows]
    else:
        windows = sorted({int(round(x)) for x in np.linspace(0, n_windows - 1, min(a["num_windows"], n_windows))})
    if a["sensor_ids"]:
        sensors = [int(s) for s in a["sensor_ids"]]
    else:
        rng = np.random.default_rng(a["sensor_seed"])
        sensors = sorted(int(s) for s in rng.choice(n_sensors_total, size=min(a["num_sensors"], n_sensors_total), replace=False))
    return windows, sensors


_EPOCH = re.compile(r"Epoch (\d+) / \d+\s*$")
_RESULT = re.compile(r"Result <(train|val|test)>: \[(.*)\]")


def parse_training_logs(run):
    """One row per epoch: train/val/test loss, MAE, RMSE, MAPE, lr and seconds, read from BasicTS's training log."""
    rows, epoch = {}, None
    for log in run.logs:
        for line in log.read_text(errors="ignore").splitlines():
            m = _EPOCH.search(line)
            if m:
                epoch = int(m.group(1))
                rows.setdefault(epoch, {"epoch": epoch})
                continue
            m = _RESULT.search(line)
            if m and epoch is not None:
                split = m.group(1)
                for item in m.group(2).split(", "):
                    key, _, value = item.partition(": ")
                    col = f"{split}_{key.split('/')[-1]}"
                    if col not in rows[epoch]:        # first one wins: the final re-evaluation repeats the last epoch's test line
                        rows[epoch][col] = float(value.split()[0])
    return pd.DataFrame([rows[e] for e in sorted(rows)])


def cli(description, need_runs=True):
    """Command line shared by the analysis scripts. Returns (config, output folder, runs)."""
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="path to config.json (default: next to run_experiments.py)")
    p.add_argument("--out", default=None, help="results folder (default: analysis.output_dir from config.json)")
    if need_runs:
        p.add_argument("--models", nargs="+", default=None, help="default: every model that has a finished run")
        p.add_argument("--dataset", default=None)
        p.add_argument("--tag", default="", help="only runs started with this --tag (default: runs without a tag)")
        p.add_argument("--ckpt-root", default=None, help="checkpoint folder (default: pems07_benchmark/checkpoints)")
    a = p.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out) if a.out else ROOT / cfg["analysis"]["output_dir"]
    runs = None
    if need_runs:
        runs = find_runs(a.models, a.tag, a.dataset, a.ckpt_root)
        if not runs:
            raise SystemExit("no finished runs found (a run needs test_metrics.json); check --tag / --models / --dataset")
        print("runs:", ", ".join(runs))
    return cfg, out, runs
