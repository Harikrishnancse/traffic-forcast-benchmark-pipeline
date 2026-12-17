"""Build the PeMS07 dataset in BasicTS's standard format, from the files already on disk. No download.

Raw data: if ../data/PEMS07_tsl/ is empty, the PeMS07 zip (about 43 MB, URL in config.json -> dataset.raw_url) is downloaded
once and converted automatically. Use --no-download to forbid that.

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
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from bench_config import load_config, steps_per_day


DEFAULT_URL = "https://huggingface.co/datasets/torchspatiotemporal/ProcessedDatasets/resolve/v1.0.0/traffic/pems07.zip"


def ensure_raw(raw, url):
    """Make sure raw/pems07.npz and raw/distance_matrix.npy exist: download the PeMS07 zip and convert it if not."""
    if (raw / "pems07.npz").exists() and (raw / "distance_matrix.npy").exists():
        return
    import pandas as pd
    print(f"raw data not found in {raw}\ndownloading {url} (about 43 MB) ...")
    raw.mkdir(parents=True, exist_ok=True)
    last = [-1]

    def progress(blocks, block_size, total):
        mb = blocks * block_size // (5 * 1024 * 1024) * 5
        if mb != last[0]:
            last[0] = mb
            print(f"  {mb} MB" + (f" of {total // (1024 * 1024)} MB" if total > 0 else ""), flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        archive, extracted = Path(tmp) / "pems07.zip", Path(tmp) / "extracted"
        urllib.request.urlretrieve(url, archive, progress)
        extracted.mkdir()
        with zipfile.ZipFile(archive) as z:
            z.extractall(extracted)
        npz, csv = next(extracted.rglob("pems07.npz")), next(extracted.rglob("distance.csv"))
        flow = np.load(npz)["data"]
        assert flow.shape == (28224, 883, 1), f"unexpected PeMS07 shape {flow.shape}"
        edges = pd.read_csv(csv)                                    # columns: from, to, cost
        dist = np.full((883, 883), np.inf, dtype=np.float32)
        dist[edges["from"].to_numpy(), edges["to"].to_numpy()] = edges["cost"].to_numpy()
        np.savez(raw / "pems07.npz", data=flow)
        np.save(raw / "distance_matrix.npy", dist)
    print(f"raw data ready in {raw}: flow {flow.shape}, {int(np.isfinite(dist).sum())} edges")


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
    p.add_argument("--url", default=None, help="PeMS07 zip to download if the raw data is missing (default: dataset.raw_url)")
    p.add_argument("--no-download", action="store_true", help="fail instead of downloading when the raw data is missing")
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
    if not a.no_download:
        ensure_raw(raw, a.url or ds.get("raw_url", DEFAULT_URL))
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
