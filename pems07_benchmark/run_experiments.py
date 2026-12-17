"""Train / evaluate models on PeMS07 with the BasicTS pipeline (BasicTS itself is used as-is, never modified).

Run from this folder (BasicTS reads `datasets/` and writes `checkpoints/` relative to the working directory):

    python prepare_pems07.py                                     # once: builds datasets/PEMS07
    python run_experiments.py --models dcrnn stgcn mtgnn         # train + evaluate
    python run_experiments.py --models dcrnn --param hidden_size=128 --tag h128
    python run_experiments.py --input-len 144 --output-len 144 --train-stride 12 --horizons 12 72 144

All settings (window, strides, training, model hyper-parameters) live in config.json; flags override it.
    python run_experiments.py --models mtgnn --dry-run           # build config + model, print, do not train

BasicTS is found automatically at ../BasicTS/src (override with the BASICTS_SRC environment variable) unless it is
already installed with pip.
"""
import argparse
import ast
import dataclasses
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                       # my_models/, registry.py
try:
    import basicts  # noqa: F401
except ImportError:
    sys.path.insert(0, os.environ.get("BASICTS_SRC", str(HERE.parent / "BasicTS" / "src")))

from torch.optim.lr_scheduler import MultiStepLR  # noqa: E402

from basicts import BasicTSLauncher  # noqa: E402
from basicts.configs import BasicTSForecastingConfig  # noqa: E402
from basicts.runners.callback import EarlyStopping, GradientClipping  # noqa: E402
from basicts.utils import get_regular_settings  # noqa: E402

from bench_config import load_config  # noqa: E402
from my_models.scalers import ZScoreScalerCompat  # noqa: E402
from my_models.strided_dataset import StridedForecastingDataset  # noqa: E402
from registry import REGISTRY  # noqa: E402


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="path to config.json (default: next to this script)")
    p.add_argument("--models", nargs="+", default=None, choices=sorted(REGISTRY), help="default: models.default in the config")
    # everything below overrides the matching config.json value when given
    p.add_argument("--dataset", default=None)
    p.add_argument("--input-len", type=int, default=None, help="input steps")
    p.add_argument("--output-len", type=int, default=None, help="forecast steps")
    p.add_argument("--train-stride", type=int, default=None, help="step between consecutive training windows")
    p.add_argument("--eval-stride", type=int, default=None, help="step between consecutive val/test windows")
    p.add_argument("--horizons", type=int, nargs="+", default=None, help="1-based steps reported separately")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--patience", type=int, default=None, help="early-stopping patience (epochs)")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--milestones", type=int, nargs="+", default=None, help="LR is multiplied by lr_gamma at these epochs")
    p.add_argument("--clip-grad", type=float, default=None)
    p.add_argument("--gpus", default=None, help='e.g. "0" for the first CUDA GPU; omit for CPU')
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                   help="override a model-config field (repeatable), e.g. --param hidden_size=128")
    p.add_argument("--tag", default="", help="suffix for the checkpoint folder, e.g. to keep runs apart")
    p.add_argument("--dry-run", action="store_true", help="build the config and model, print a summary, do not train")
    return p.parse_args()


def parse_overrides(items):
    out = {}
    for item in items:
        key, _, value = item.partition("=")
        try:
            out[key.strip()] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[key.strip()] = value
    return out


def resolve(a, cfg):
    """Merge config.json with command-line overrides into one flat settings object."""
    w, t = cfg["window"], cfg["training"]
    pick = lambda cli, val: val if cli is None else cli
    s = argparse.Namespace(
        dataset=pick(a.dataset, cfg["dataset"]["name"]),
        input_len=pick(a.input_len, w["input_len"]), output_len=pick(a.output_len, w["output_len"]),
        train_stride=pick(a.train_stride, w["train_stride"]), eval_stride=pick(a.eval_stride, w["eval_stride"]),
        horizons=pick(a.horizons, w["horizons"]),
        epochs=pick(a.epochs, t["epochs"]), patience=pick(a.patience, t["patience"]),
        batch_size=pick(a.batch_size, t["batch_size"]), lr=pick(a.lr, t["lr"]),
        weight_decay=pick(a.weight_decay, t["weight_decay"]), milestones=pick(a.milestones, t["lr_milestones"]),
        lr_gamma=t["lr_gamma"], clip_grad=pick(a.clip_grad, t["clip_grad"]), loss=t["loss"],
        seed=pick(a.seed, t["seed"]), gpus=pick(a.gpus, t["gpus"]),
        models=a.models or cfg["models"]["default"], param=a.param, tag=a.tag, dry_run=a.dry_run)
    bad = [h for h in s.horizons if not 1 <= h <= s.output_len]
    if bad:
        raise SystemExit(f"horizons {bad} are outside 1..output_len ({s.output_len})")
    return s


def check_dataset(s, cfg, meta):
    """The window/stride/model settings are read at run time, but the split and aggregation are baked into the
    dataset files by prepare_pems07.py: make sure the files match config.json."""
    want = [cfg["dataset"]["split"][k] for k in ("train", "val", "test")]
    have = meta["regular_settings"]["train_val_test_ratio"]
    problems = []
    if [round(x, 6) for x in want] != [round(x, 6) for x in have]:
        problems.append(f"split: config {want} vs dataset {have}")
    if cfg["dataset"]["aggregate_steps"] != meta.get("aggregate_steps", 1):
        problems.append(f"aggregate_steps: config {cfg['dataset']['aggregate_steps']} vs dataset {meta.get('aggregate_steps', 1)}")
    if problems and s.dataset == cfg["dataset"]["name"]:
        raise SystemExit("datasets/%s was built with different settings than config.json (%s). "
                         "Re-run `python prepare_pems07.py`." % (s.dataset, "; ".join(problems)))
    for pr in problems:
        print("WARNING (dataset differs from config.json, the dataset files are used):", pr)


TRAINING_KEYS = {"epochs": "epochs", "patience": "patience", "batch_size": "batch_size", "lr": "lr",
                 "weight_decay": "weight_decay", "lr_milestones": "milestones", "clip_grad": "clip_grad"}


def for_model(name, a, s, cfg):
    """Per-model overrides from models.<name>.training in config.json (a command-line flag still wins)."""
    s = argparse.Namespace(**vars(s))
    for key, value in cfg["models"].get(name, {}).get("training", {}).items():
        attr = TRAINING_KEYS[key]
        if getattr(a, attr, None) is None:                  # not set on the command line
            setattr(s, attr, value)
    return s


def build_config(name, a, s, cfg, meta, regular):
    num_nodes = meta["num_vars"]
    model_cls, config_cls, defaults = REGISTRY[name]()
    cli_params = parse_overrides(a.param)
    block = {k: v for k, v in cfg["models"].get(name, {}).items() if k != "training"}   # "training" = per-model overrides
    values = {"input_len": s.input_len, "output_len": s.output_len, "num_features": num_nodes,
              "dataset_name": s.dataset, "num_time_in_day": meta.get("steps_per_day", 288),
              **defaults, **block, **cli_params}
    accepted = {f.name for f in dataclasses.fields(config_cls)}
    unknown = (set(cli_params) | set(block)) - accepted
    if unknown:
        raise SystemExit(f"{name}: unknown parameter(s) {sorted(unknown)}; valid: {sorted(accepted)}")
    model_config = config_cls(**{k: v for k, v in values.items() if k in accepted})

    suffix = f"_{s.tag}" if s.tag else ""
    return BasicTSForecastingConfig(
        model=model_cls, model_config=model_config,
        dataset_name=s.dataset, input_len=s.input_len, output_len=s.output_len, use_timestamps=True,
        dataset_type=StridedForecastingDataset,
        dataset_params={"train_stride": s.train_stride, "eval_stride": s.eval_stride},
        gpus=s.gpus, seed=s.seed, batch_size=s.batch_size,
        # data / metrics follow the dataset's own `regular_settings` (meta.json), exactly as BasicTS prescribes
        scaler=ZScoreScalerCompat,  # same z-score as BasicTS's, works with current NumPy/PyTorch (see my_models/scalers.py)
        norm_each_channel=regular["norm_each_channel"], rescale=regular["rescale"], null_val=regular["null_val"],
        metrics=regular["metrics"], target_metric="MAE", loss=s.loss,
        num_epochs=s.epochs,
        optimizer_params={"lr": s.lr, "weight_decay": s.weight_decay},
        lr_scheduler=MultiStepLR, lr_scheduler_params={"milestones": s.milestones, "gamma": s.lr_gamma},
        callbacks=[EarlyStopping(s.patience), GradientClipping(s.clip_grad)],
        eval_horizons=s.horizons, save_results=True,
        ckpt_save_dir=f"checkpoints/{name}{suffix}/{s.dataset}_{s.epochs}_{s.input_len}_{s.output_len}",
    )


def main():
    a = parse()
    cfg = load_config(a.config)
    s = resolve(a, cfg)
    if s.gpus is not None and "CUDA_VISIBLE_DEVICES" not in os.environ:
        # BasicTS needs the GPUs asked for to be the only ones visible: "--gpus 1" uses physical GPU 1 and nothing else
        os.environ["CUDA_VISIBLE_DEVICES"] = str(s.gpus)
        s.gpus = ",".join(str(i) for i in range(len(str(s.gpus).split(","))))
    regular = get_regular_settings(s.dataset)
    with open(f"datasets/{s.dataset}/meta.json") as f:
        meta = json.load(f)
    check_dataset(s, cfg, meta)
    for name in s.models:
        sm = for_model(name, a, s, cfg)
        bcfg = build_config(name, a, sm, cfg, meta, regular)
        print(f"\n=== {name} | {s.dataset} | in {s.input_len} -> out {s.output_len} | stride train {s.train_stride} "
              f"/ eval {s.eval_stride} | split {meta['regular_settings']['train_val_test_ratio']} | batch {sm.batch_size} | ckpt: {bcfg.ckpt_save_dir}")
        if s.dry_run:
            model = bcfg.model(bcfg.model_config)
            print("    parameters:", sum(p.numel() for p in model.parameters()))
            continue
        BasicTSLauncher.launch_training(bcfg)


if __name__ == "__main__":
    main()
