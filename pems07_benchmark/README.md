# PeMS07 benchmark on BasicTS

Everything of yours lives in this folder. **`../BasicTS/` is the unmodified upstream clone**; it is only put on the
Python path (`../BasicTS/src`), never edited or installed in place.

```
traffic-ML-baseline-models/
├── BasicTS/                  upstream BasicTS v1.1, untouched
├── data/PEMS07_tsl/          raw PeMS07 (pems07.npz + distance_matrix.npy), already on disk
└── pems07_benchmark/         <- this folder
    ├── config.json           ALL settings: split, window, strides, training, model hyper-parameters
    ├── bench_config.py       loads + validates config.json
    ├── prepare_pems07.py     raw files -> datasets/PEMS07 in BasicTS's format (no download)
    ├── run_experiments.py    train + evaluate any registered model with the BasicTS pipeline
    ├── registry.py           name -> (model class, config class, fallback params); real values come from config.json
    ├── my_models/            your models: simple GCN, DCRNN, STGCN, MTGNN, AGCRN (PyG / PyG-Temporal layers)
    ├── PeMS07_BasicTS_GPU.ipynb  GPU run of simplegcn / stid / stgcn / agcrn (self-contained: embeds the code, so it must be updated by hand if the code or config.json change)
    ├── analysis/             post-processing: CSV exports, aggregated comparison, figures (see below)
    ├── requirements.txt
    ├── datasets/             created by prepare_pems07.py
    └── checkpoints/          created by BasicTS (weights, logs, test predictions)
```

## Status
Verified on Python 3.13 / torch 2.15 / BasicTS 1.1.0: the dataset builds, and **all of dcrnn, stgcn, mtgnn and the built-in
stid** completed a 1-epoch BasicTS run (train, validation, test, best-checkpoint reload, horizon metrics,
`test_metrics.json`, saved predictions). The three own models were run on a small slice (`PEMS07_tiny`, 3000 steps,
about 4-6 minutes each on CPU) and STID on the full dataset (24 s). The smoke-test MAEs are meaningless (1 epoch).
**No full-length training run has been done yet.**

**Setup now: 24 h in -> next 24 h out** (288 -> 288 steps of 5 minutes; these are the defaults of `run_experiments.py`).
At that length DCRNN, STGCN and MTGNN are impractically slow (rough CPU estimates: about 15 h, 56 h and 20 h per epoch),
so the first model is `simplegcn` (`my_models/simple_gcn.py`, 64k parameters, about 0.16 s per batch of 64 on CPU).
It passed a 1-epoch smoke run at 288 -> 288 on `PEMS07_tiny`.

Smoke test: `python prepare_pems07.py --name PEMS07_tiny --limit-steps 3000`, then
`python run_experiments.py --models dcrnn --dataset PEMS07_tiny --epochs 1 --tag smoke`.

One compatibility fix lives outside BasicTS: `my_models/scalers.py` (BasicTS's ZScoreScaler crashes with current
NumPy/PyTorch when `norm_each_channel=False`; the subclass computes the same statistics).

## Steps
```bash
cd pems07_benchmark
# 1. environment (see requirements.txt; a Python 3.10/3.11 venv is the safest)
# 2. dataset, once
python prepare_pems07.py
# 3. check that the config and models build, without training
python run_experiments.py --models simplegcn --dry-run
# 4. real run (defaults: 288 -> 288, 30 epochs, patience 10, horizons 1 h / 6 h / 12 h / 24 h)
python run_experiments.py --models simplegcn
```
CPU is the default; on a CUDA machine (Colab) add `--gpus 0`. BasicTS does not use Apple's MPS GPU, so on this Mac
runs are CPU-only (slow, especially DCRNN).

## Results, comparison and plots (analysis/)
Run these from `pems07_benchmark/` **after training has finished** (a run only counts once it has a `test_metrics.json`;
nothing here starts automatically).

**Individually, in this order** (the 2nd and 3rd read what the 1st wrote; if you run them first they stop and say so):
```bash
python analysis/export_results.py      # 1. predictions, window errors, training logs, run details -> CSV
python analysis/aggregate_results.py   # 2. final comparison table (comparison.csv / .md)
python analysis/plot_results.py        # 3. figures
```
Once the CSVs exist you can re-run just one step, e.g. only `plot_results.py` after changing `plot_windows` in config.json.

**Combined, in one command:**
```bash
python analysis/run_analysis.py                            # export + aggregate + plot
python analysis/run_analysis.py --steps export aggregate   # same without the figures (steps: export, aggregate, plot)
```

**Chained after training** (the analysis only starts if training exits without an error):
```bash
nohup sh -c "python run_experiments.py --models simplegcn stid stgcn agcrn --gpus 0 && python analysis/run_analysis.py" > logs/full_run.log 2>&1 &
```

**Options**

| Flag | Works with | Meaning |
|---|---|---|
| `--models simplegcn stid` | export, plot, run_analysis | only these models (default: every model with a finished run) |
| `--tag <t>` | export, plot, run_analysis | use runs started with `run_experiments.py --tag <t>` (default: runs without a tag; e.g. `--tag timing` for the 1-epoch timing runs) |
| `--out <folder>` | all | results folder (default: `analysis.output_dir` in config.json, i.e. `results/`) |
| `--dataset`, `--ckpt-root`, `--config` | export, plot, run_analysis | pick a dataset, a checkpoint folder, another config.json |

`aggregate_results.py` only reads the CSVs, so it takes `--out` (and `--config`) but not `--models` / `--tag`: if you exported
with a different `--out`, pass the same one to it.

Everything is written to `results/` (folder set by `analysis.output_dir` in config.json):

| File | Content |
|---|---|
| `predictions_<model>.csv` | actual vs predicted, every forecast step, for the selected windows x sensors (one file per model) |
| `predictions_all_models.csv` | the same rows with one `pred_<model>` column per model |
| `inputs_subset.csv` | the observed input flow of the selected windows / sensors |
| `window_errors.csv` | MAE / RMSE / MAPE of **every** test window, per model |
| `training_log.csv` | one row per epoch per model: train / val / test loss, MAE, RMSE, MAPE, learning rate, seconds |
| `run_details.csv` | per model: settings, parameters, best epoch, time per epoch, number of test windows, run folder |
| `horizon_metrics.csv` | test MAE / RMSE / MAPE overall and at each reported horizon |
| `comparison.csv` / `comparison.md` | **final aggregation**: one row per model + average, ranked by MAE |
| `figures/forecast_window<W>.png` | input + actual + every model's forecast, one panel per sensor |
| `figures/training_curves.png`, `metrics_comparison.png`, `horizon_mae.png`, `window_error_over_time.png` | training curves, metric bars, error by horizon, error along the test period |

The full test set can be billions of values (stride 1: about 5 GB per array per model), so the prediction CSVs cover a
selection: `analysis.num_windows` evenly spaced test windows (or `window_indices`) and `analysis.num_sensors` sensors
(random with `sensor_seed`, or `sensor_ids`). Window errors and all summary metrics use **every** test window. BasicTS's
own `test_results/` (raw arrays) stays in `checkpoints/` and is read lazily, never loaded whole. Models are only directly
comparable if they ran with the same window settings; the script warns when they did not.

## Running on a GPU machine (terminal)
Alternative: `PeMS07_BasicTS_GPU.ipynb` does the same in Colab. Start from the project root (the folder that holds `pems07_benchmark/`).

```bash
# 1. code + BasicTS (pinned, unmodified; BasicTS is not part of this repo)
git clone https://github.com/Harikrishnancse/traffic-forcast-benchmark-pipeline.git traffic-ML-baseline-models && cd traffic-ML-baseline-models
git clone https://github.com/GestaltCogTeam/BasicTS.git && git -C BasicTS checkout af710259415757970cb43cbac6a31d4aad4b13ba

# 2. environment
python3 -m venv pems07_benchmark/.venv && source pems07_benchmark/.venv/bin/activate
pip install torch torch_geometric easy-torch==1.3.3 tables transformers easydict setproctitle sympy openpyxl pandas scikit-learn scipy tqdm tensorboard networkx matplotlib cython decorator
pip install --no-deps torch-geometric-temporal
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # skip `torch` above if CUDA torch is already installed

# 3. raw data is not in the repo: `prepare_pems07.py` (step 4) downloads it automatically the first time (about 43 MB,
#    URL = dataset.raw_url in config.json) and converts it into ../data/PEMS07_tsl/. Nothing to do here.
#    (Already have the data on another machine? Copy it instead:  scp -r data/PEMS07_tsl <user>@<gpu-host>:<path>/traffic-ML-baseline-models/data/
#     and run step 4 with --no-download to forbid any download.)

# 4. build the dataset (downloads the raw data first if it is missing), check that the models build
cd pems07_benchmark && python prepare_pems07.py
python run_experiments.py --models simplegcn stid stgcn agcrn --gpus 0 --dry-run

# 5. time one epoch per model first
python run_experiments.py --models simplegcn stid stgcn agcrn --gpus 0 --epochs 1 --tag timing 2>&1 | tee logs/timing.log

# 6. full run, in the background so it survives a closed terminal
mkdir -p logs && nohup python run_experiments.py --models simplegcn stid stgcn agcrn --gpus 0 > logs/full_run.log 2>&1 &
tail -f logs/full_run.log

# 7. when training has finished (it is NOT started automatically): CSVs, comparison table and figures -> results/
python analysis/export_results.py
python analysis/aggregate_results.py
python analysis/plot_results.py
```
Results: `checkpoints/<model>/PEMS07_30_288_288/<hash>/test_metrics.json`. `--gpus 0` uses GPU 0 and `--gpus 1` uses GPU 1 (the script hides the other GPUs itself, so this also works on a multi-GPU machine). To use two GPUs at once, run two models in two terminals, one per `--gpus`.
If a run is too slow, shorten it from the command line (`--epochs 15 --train-stride 4`) or in `config.json`; if AGCRN runs out
of GPU memory, add `--batch-size 8` for it. To keep the checkpoints and logs out of git, they are in the repo's `.gitignore`.

## config.json: every setting in one place
| Section | Keys | Effect |
|---|---|---|
| `dataset` | `split` (train/val/test ratios), `aggregate_steps` (1 = 5-min data, 12 = hourly means), `norm_each_channel`, `rescale`, `null_val`, `metrics` | baked into the dataset files: **re-run `python prepare_pems07.py`** after changing (the runner refuses to start if the files and config disagree) |
| `window` | `input_len`, `output_len`, `train_stride`, `eval_stride`, `horizons` | read at run time; window size = input_len + output_len; stride = steps between consecutive windows (1 = BasicTS default; stride 288 = one window per day on 5-min data) |
| `training` | `epochs`, `patience`, `batch_size`, `lr`, `weight_decay`, `lr_milestones`, `lr_gamma`, `clip_grad`, `loss`, `seed`, `gpus` | optimiser / schedule / early stopping |
| `models` | `default` (models to run when `--models` is omitted) and one block of hyper-parameters per model | `registry.py` only supplies fallbacks |

Command-line flags override the file, e.g. `python run_experiments.py --input-len 144 --output-len 144 --train-stride 12 --horizons 12 72 144`.
`--param key=value` overrides one model hyper-parameter. Strides are implemented by `my_models/strided_dataset.py`
(a subclass of BasicTS's dataset, so BasicTS stays untouched). For another split or resolution next to the main
one, build it under a new name: `python prepare_pems07.py --name PEMS07_hourly --aggregate-steps 12`, then
`python run_experiments.py --dataset PEMS07_hourly --input-len 24 --output-len 24 --horizons 1 6 12 24`.

AGCRN unrolls the whole 288-step input, so it uses `checkpoint_every` (recompute activations in chunks) and its own
`models.agcrn.training.batch_size` (16) in config.json; a `training` block inside any model's entry overrides the global
training values for that model only.

## What the protocol is
Everything comes from BasicTS and the dataset's `meta.json` (`regular_settings`), not from this repo:
288 steps (24 h) in -> next 288 steps (24 h) out, sliding by 1 step (default; `window.*_stride` in config.json); 60/20/20 chronological split, global z-score fitted on train, loss = masked MAE,
metrics MAE / RMSE / MAPE with zero readings masked (`null_val = 0`), validation-based checkpoint selection, test
evaluation of the best checkpoint, horizons 12 / 72 / 144 / 288 (1 h / 6 h / 12 h / 24 h) reported separately.
Windows (stride 1, never crossing a split): train 16,359, validation 5,069, test 5,071.
Model inputs: flow + time-of-day + day-of-week (`use_time_features`, switch off with `--param use_time_features=False`).

## Adding a model later
1. Create `my_models/<name>.py` with a model class and a config class (copy `my_models/dcrnn.py`). The model's
   `forward(self, inputs, inputs_timestamps=None)` takes `[B, L, N]` and returns `[B, output_len, N]`; the config is a
   dataclass inheriting `basicts.configs.BasicTSModelConfig`.
2. Add one loader function and one line to `registry.py`.
3. `python run_experiments.py --models <name>`.

Models that already ship with BasicTS (e.g. `STID`, `StemGNN`, or any in `BasicTS/src/basicts/models/`) are added the
same way, importing them from `basicts.models.<Name>` (see the `stid` entry). No file inside `BasicTS/` changes.

## Notes
- DCRNN / STGCN / MTGNN are **not** part of BasicTS 1.1; here they wrap the PyTorch Geometric Temporal layers
  (DCRNN cell, STConv block, MTGNN). DCRNN is a single recurrent cell with a linear head, not the paper's multi-layer
  encoder-decoder; MTGNN learns its own graph and does not use the road graph.
- The graph is BasicTS's binary adjacency (`adj_mx.pkl`: 1 where two sensors are connected), not distance-weighted.
- BasicTS trains on **all** windows every epoch (no subsampling), so epochs are about 4x slower than in the earlier,
  reduced-budget runs.
- Earlier results (different code, protocol, subsampled training) are not comparable with the numbers from this pipeline.
