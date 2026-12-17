"""Loads config.json (the one file that holds all experiment settings)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_PATH = HERE / "config.json"


def load_config(path=None):
    """Return the config as a dict. Keys starting with '_' (comments) are dropped. Validates the obvious mistakes."""
    path = Path(path) if path else DEFAULT_PATH
    cfg = json.loads(path.read_text())
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    check(cfg)
    return cfg


def check(cfg):
    split = cfg["dataset"]["split"]
    if abs(sum(split.values()) - 1.0) > 1e-6 or any(v <= 0 for v in split.values()):
        raise SystemExit(f"config: dataset.split must be positive and sum to 1, got {split}")
    w = cfg["window"]
    if min(w["input_len"], w["output_len"], w["train_stride"], w["eval_stride"]) < 1:
        raise SystemExit("config: window lengths and strides must be >= 1")
    bad = [h for h in w["horizons"] if not 1 <= h <= w["output_len"]]
    if bad:
        raise SystemExit(f"config: window.horizons {bad} are outside 1..output_len ({w['output_len']})")
    k, base = cfg["dataset"]["aggregate_steps"], cfg["dataset"]["base_steps_per_day"]
    if k < 1 or base % k:
        raise SystemExit(f"config: dataset.aggregate_steps ({k}) must divide base_steps_per_day ({base})")


def steps_per_day(cfg):
    d = cfg["dataset"]
    return d["base_steps_per_day"] // d["aggregate_steps"]
