"""Build the PeMS07 dataset in BasicTS's standard format, from the files already on disk. No download.

Reads   ../data/PEMS07_tsl/pems07.npz            flow, shape (28224, 883, 1)
        ../data/PEMS07_tsl/distance_matrix.npy   road distance, finite where two sensors are connected
        config.json                              split ratios, optional time aggregation, normalisation/metric settings
Writes  datasets/<name>/{train,val,test}_data.npy          float32 (T_split, 883)
        datasets/<name>/{train,val,test}_timestamps.npy    float32 (T_split, 2): time-of-day, day-of-week in [0, 1)
        datasets/<name>/adj_mx.pkl                         symmetric 0/1 connectivity matrix (883, 883)
        datasets/<name>/meta.json                          description + `regular_settings`

This mirrors BasicTS's own scripts/data_preparation/PEMS07 (same timestamp features, same regular settings); it only
differs in reading the local TorchSpatiotemporal copy of the raw data and in taking its settings from config.json.
BasicTS itself is not modified: the output goes to this folder's `datasets/`, which BasicTS reads (relative to the cwd).

    python prepare_pems07.py                                        # full dataset, settings from config.json
    python prepare_pems07.py --name PEMS07_tiny --limit-steps 3000  # small copy for smoke tests
    python prepare_pems07.py --name PEMS07_hourly --aggregate-steps 12   # hourly means (12 x 5 min) under another name
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from bench_config import load_config, steps_per_day


def aggregate(data, k):
    """Mean of every k consecutive steps, ignoring zero (= missing) readings; 0 if all k are missing."""
    if k == 1:
        return data
    T = data.shape[0] // k * k
    blocks = data[:T].reshape(T // k, k, -1)
    valid = blocks != 0
    count = valid.sum(axis=1)
    return np.where(count > 0, blocks.sum(axis=1) / np.maximum(count, 1), 0.0).astype(np.float32)


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None, help="path to config.json (default: next to this script)")
    p.add_argument("--raw", default=None, help="raw data folder (default: dataset.raw_dir from the config)")
    p.add_argument("--name", default=None, help="dataset folder / name under datasets/ (default: dataset.name)")
    p.add_argument("--limit-steps", type=int, default=0, help="use only the first N raw time steps (small smoke-test copy)")
    p.add_argument("--aggregate-steps", type=int, default=None, help="override dataset.aggregate_steps")
    p.add_argument("--split", type=float, nargs=3, metavar=("TRAIN", "VAL", "TEST"), default=None, help="override dataset.split")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    cfg = load_config(a.config)
    ds = cfg["dataset"]
    if a.aggregate_steps:
        ds["aggregate_steps"] = a.aggregate_steps
    if a.split:
        ds["split"] = dict(zip(("train", "val", "test"), a.split))
    from bench_config import check
    check(cfg)

    name = a.name or ds["name"]
    raw = Path(a.raw or ds["raw_dir"])
    if not raw.is_absolute():
        raw = (here / raw).resolve()
    out = Path(a.out or here / "datasets" / name)
    out.mkdir(parents=True, exist_ok=True)

    data = np.load(raw / "pems07.npz")["data"]
    if data.ndim == 3:
        data = data[..., 0]                                   # flow channel -> (T, N)
    data = data.astype(np.float32)
    assert data.shape == (28224, 883), f"unexpected PeMS07 shape {data.shape}"
    if a.limit_steps:
        data = data[: a.limit_steps]
    k, spd = ds["aggregate_steps"], steps_per_day(cfg)
    data = aggregate(data, k)
    T, N = data.shape

    i = np.arange(T)
    timestamps = np.stack([(i % spd) / spd, ((i // spd) % 7) / 7], axis=-1).astype(np.float32)

    split = ds["split"]
    n_train, n_val = int(T * split["train"]), int(T * split["val"])
    cuts = {"train": (0, n_train), "val": (n_train, n_train + n_val), "test": (n_train + n_val, T)}
    for part, (lo, hi) in cuts.items():
        np.save(out / f"{part}_data.npy", data[lo:hi])
        np.save(out / f"{part}_timestamps.npy", timestamps[lo:hi])
        print(f"{part}: data {data[lo:hi].shape}, timestamps {timestamps[lo:hi].shape}")

    dist = np.load(raw / "distance_matrix.npy")
    adj = np.isfinite(dist)
    np.fill_diagonal(adj, False)
    adj = (adj | adj.T).astype(np.float32)                    # BasicTS stores a symmetric 0/1 adjacency
    with open(out / "adj_mx.pkl", "wb") as f:
        pickle.dump(adj, f)
    print(f"adj_mx: {adj.shape}, {int(adj.sum())} directed edges")

    meta = {
        "name": name, "domain": "traffic flow", "frequency (minutes)": 1440 // spd,
        "shape": [T, N], "timestamps_shape": [T, 2],
        "timestamps_description": ["time of day", "day of week"],
        "num_time_steps": T, "num_vars": N, "has_graph": True,
        "steps_per_day": spd, "aggregate_steps": k,
        "regular_settings": {
            "train_val_test_ratio": [split["train"], split["val"], split["test"]],
            "norm_each_channel": ds["norm_each_channel"], "rescale": ds["rescale"],
            "metrics": ds["metrics"], "null_val": ds["null_val"],
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=4))
    print("written to", out)


if __name__ == "__main__":
    main()
