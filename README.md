# Traffic forecasting benchmark (PEMS07M)

A benchmark of graph deep learning models and spatio-temporal foundation models on **PEMS07M**: 228 sensors, traffic speed in mph, 5-minute sampling. It is the reference for a future Indian-context benchmark.

- **Task:** forecast the next 288 steps (24 h) from the last 288 steps (24 h).
- **Split:** chronological, with train, validation and test at 50 % / 10 % / 40 %. This gives 4,493 test windows.
- **Metrics:** MAE, RMSE, MAPE, MedAE (median absolute error) and GMAE (geometric mean absolute error). All except MAPE skip points where the true value is 0 (missing); MAPE skips points where it is ≤ 0.001. They are reported for the average over all horizon steps and at 1 h, 3 h, 6 h, 12 h and 24 h.
- **Tested on:** one NVIDIA RTX 4090 (24 GB), Python 3.11, torch 2.14, chronos-forecasting 3.0.0.

The code base is [OpenCity](https://github.com/HKUDS/OpenCity), extended with run tags, saved test predictions, a comparison script and new models (see [Credits](#credits)).

---

## 1. Set up a new machine

### 1.1 Requirements

- Linux with an NVIDIA GPU and a working driver (check with `nvidia-smi`). A CPU or a Mac also runs everything, but slowly.
- Python 3.10 or 3.11, `git`, `curl` and `unzip`.
- A few GB of disk for data and weights (PEMS07M is 22 MB, the OpenCity checkpoints 130 MB, and the three Chronos checkpoints are the bulk). Each run adds about 0.6 GB of saved predictions (float16) in `results/`, plus 1.2 GB once for the shared test targets.

### 1.2 Clone the repository

```bash
git clone https://github.com/Harikrishnancse/traffic-forcast-benchmark-pipeline.git
```
```bash
cd traffic-forcast-benchmark-pipeline
```

### 1.3 Create the Python environment

```bash
python3.11 -m venv .venv
```
```bash
source .venv/bin/activate
```
```bash
pip install --upgrade pip
```

Install the CUDA build of PyTorch that matches your driver first. For CUDA 12.4 drivers:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Then install the rest:

```bash
pip install -r requirements.txt
```

Check that the GPU is visible:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 1.4 Download the data and weights

```bash
bash download_data.sh
```

This fetches everything from Hugging Face and skips files that already exist:

| What | Goes to |
|---|---|
| PEMS07M dataset (`PEMS07M.npz`, `PEMS07M_rn_adj.npy`) | `data/PEMS07M/` |
| OpenCity Plus / Base / Mini checkpoints | `model_weights/OpenCity/OpenCity-{plus,base,mini}.pth` |
| Chronos-2, Chronos-3-base, Chronos-Bolt-base | `model_weights/Chronos/<name>/{config.json, model.safetensors}` |

To download other OpenCity datasets as well:

```bash
bash download_data.sh PEMS07M METR_LA PEMS_BAY
```

Datasets and weights are gitignored, so run this on every new machine. Chronos is loaded only from these local folders and never fetched at run time.

### 1.5 Check the setup without running anything

```bash
LIST=1 bash run_all.sh
```
```bash
DRY_RUN=1 TAGS=new bash run_all.sh
```

---

## 2. Run the benchmark

Run everything from the repository root with the venv active. `run_all.sh` runs the selected models one after another on one GPU. Then it runs `analysis/compare.py`, which compares every run saved so far.

### 2.1 Choose what to run with tags

| Command | Runs |
|---|---|
| `bash run_all.sh` | Default set: STGCN, AGCRN, GWN + OpenCity Plus/Base/Mini zero-shot |
| `TAGS=new bash run_all.sh` | Only the newly added models: CustomGCN, CustomGNN, Chronos-2, Chronos-3-base, Chronos-Bolt-base, OpenCity-ICL |
| `TAGS=custom bash run_all.sh` | CustomGCN + CustomGNN |
| `TAGS=core bash run_all.sh` | All 10 baselines + CustomGCN + CustomGNN + zero-shot OpenCity Plus + Chronos-3-base (14 runs); no fine-tuning |
| `TAGS=chronos bash run_all.sh` | The three Chronos zero-shot runs |
| `TAGS=icl bash run_all.sh` | OpenCity Plus corrected with its own past errors, static and rolling (see [OpenCity-ICL](#opencity-icl)) |
| `TAGS=stfm bash run_all.sh` | Spatio-temporal foundation models: OpenCity (including ICL) + Chronos-2/3 |
| `TAGS=baseline bash run_all.sh` | All 10 graph baselines |
| `TAGS="new,opencity" bash run_all.sh` | Several tags: a run is picked if it has any of them |
| `MODELS="CustomGNN Chronos2-zeroshot" bash run_all.sh` | Exact run names |
| `FINETUNE=1 bash run_all.sh` | Default set + OpenCity linear-probe fine-tuning |

Other options can be combined with any of the above:

| Variable | Default | Meaning |
|---|---|---|
| `DATASET` | `PEMS07M` | Dataset folder(s) under `data/`, space- or comma-separated (see [Datasets](#datasets)) |
| `EPOCHS` | `30` | Training epochs; early stopping on validation loss, patience 15 |
| `BATCH_SIZE` | `64` | Windows per batch: one number, or per dataset as `PEMS07M:64 ECity_speed:32`; lower it for big graphs |
| `GPU` | `0` | Which GPU to use |
| `BASELINES` | `STGCN AGCRN GWN` | Which baselines are in the default set |
| `SAVE_WEIGHTS=1` | off | Keep each trained run's best-validation model in `model_weights/<Model>/<DATASET>_<run>.pth` |
| `DRY_RUN=1` | off | Print the commands only |
| `LIST=1` | off | List every run with its tags |

Example: train only the two custom models for 50 epochs on GPU 1:

```bash
EPOCHS=50 GPU=1 TAGS=custom bash run_all.sh
```

The same runs on the ECity speed data, with smaller batches for its 602-sensor graph:

```bash
DATASET=ECity_speed BATCH_SIZE=32 TAGS=custom bash run_all.sh
```

Both datasets in one call, one after the other, each with its own batch size and its own results:

```bash
DATASET="PEMS07M ECity_speed" BATCH_SIZE="PEMS07M:64 ECity_speed:32" TAGS=custom bash run_all.sh
```

`BATCH_SIZE` takes a single number for every dataset (`BATCH_SIZE=32`) or `NAME:size` pairs. A dataset without a pair uses the plain number if one is given, otherwise the config default (64).

### Datasets

| `DATASET` | Sensors | Data | Length | Test windows | Disk per run |
|---|---|---|---|---|---|
| `PEMS07M` (default) | 228 | Speed (mph), 5 min, weekdays only | 44 days | 4,493 | 0.6 GB + 1.2 GB targets once |
| `ECity_speed` | 602 | Speed, 5 min, every day | 60 days (17,280 steps) | 6,337 | 2.2 GB + 4.4 GB targets once |

ECity is not downloaded by `download_data.sh`. Copy `ECity_speed.npz` and `ECity_speed_rn_adj.npy` into `data/ECity_speed/` yourself. Its first day's weekday is not documented: Monday is assumed (`week_start = 1` in `lib/data_process.py`). This affects only the day-of-week feature used by CustomGNN and OpenCity. CustomGNN's graph attention grows with the square of the number of sensors: with 602 sensors, use `BATCH_SIZE=16` or `32` if it runs out of memory.

### 2.2 All runs and their tags

| Run name | Type | Tags |
|---|---|---|
| STGCN, TGCN, AGCRN, ASTGCN, STSGCN | Graph convolution baselines (trained) | `core baseline gcn` |
| GWN, MTGNN, MSDR | Graph neural network baselines (trained) | `core baseline gnn` |
| PDFormer, STWA | Spatio-temporal transformer baselines (trained) | `core baseline transformer` |
| OpenCity-plus-zeroshot | Spatio-temporal foundation model, no training | `default core opencity stfm zeroshot` |
| OpenCity-{base,mini}-zeroshot | Spatio-temporal foundation model, no training | `default opencity stfm zeroshot` |
| OpenCity-{plus,base,mini}-finetune | OpenCity with only the output layer trained | `opencity stfm finetune` |
| **CustomGCN** | New: K-hop GCN on the road graph + gated dilated temporal convolutions | `new core custom gcn` |
| **CustomGNN** | New: graph attention over road-graph neighbours + learned adaptive graph + temporal Transformer + time-of-day / day-of-week embeddings | `new core custom gnn` |
| **Chronos2-zeroshot** | New: Chronos-2; the 228 sensors of a window are forecast jointly, so it attends across sensors | `new stfm tsfm chronos zeroshot` |
| **Chronos3-base-zeroshot** | New: Chronos-3-base, joint across sensors like Chronos-2 | `new core stfm tsfm chronos zeroshot` |
| **ChronosBolt-base-zeroshot** | New: Chronos-Bolt-base, each sensor on its own | `new tsfm chronos zeroshot` |
| **OpenCity-plus-ICL-static** | New: frozen OpenCity Plus + retrieved errors from the training period | `new opencity stfm icl` |
| **OpenCity-plus-ICL-rolling** | New: the same, but the memory also grows during the test period | `new opencity stfm icl` |

Chronos is a time-series foundation model. In this benchmark it counts as a spatio-temporal foundation model only in its joint (multivariate) mode, where it shares information across sensors. It does not use the road graph.

#### OpenCity-ICL

OpenCity's weights stay frozen. The model stores OpenCity's errors on past windows (one per hour). For each test window it finds the most similar past windows and adds a weighted mean of their errors to the forecast. Similarity uses the input history, OpenCity's forecast and the time of day. The key set, number of neighbours, temperature and strength are chosen on the validation period; the choice is printed in the run's log. Settings are in `conf/OpenCityICL/OpenCityICL.conf`.

- **Static** retrieves only from the training period. Use this one to compare with the other models.
- **Rolling** also retrieves from later windows, including test windows, once their true values are known at the forecast time. The other models do not get this information, so report it as an online setting.

Neither is strictly zero-shot: both use errors from the training period and tune on the validation period.

### 2.3 Run one model directly

`run_all.sh` calls `model/Run.py`. You can also call it yourself, from inside `model/`:

```bash
cd model && python Run.py -mode ori -model CustomGCN --real_value False --epochs 30 -run_name CustomGCN
```
```bash
cd model && python Run.py -mode test -model Chronos --real_value True --chronos_model chronos-2 --chronos_multivariate True -run_name Chronos2-zeroshot
```

Modes:

- `ori`: train from scratch, then test.
- `test`: test only. Use it for zero-shot runs.
- `eval`: OpenCity linear-probe fine-tuning.

Model settings are in `conf/<Model>/<Model>.conf`. Any setting in those files can be overridden on the command line as `--<name> <value>`.

---

## 3. Outputs

| Output | Location |
|---|---|
| Full log of each run (ends with `Average Horizon, MAE: …, RMSE: …, MAPE: …`) | `logs/<DATASET>/<run>.log` |
| Trained weights | Not saved by default, to save disk. With `SAVE_WEIGHTS=1`: the best-validation model in `model_weights/<Model>/<DATASET>_<run>.pth` |
| Every test window's prediction, `[4493, 288, 228]`, real units, float16 (about 0.6 GB) | `results/PEMS07M/<run>/predictions.npy`, `meta.json` |
| Ground truth for those windows, float32, saved once and shared by every run with the same split (about 1.2 GB) | `results/PEMS07M/test_targets/his288_pred288_val0.1_test0.4.npy` |
| One row per run: average and per-horizon metrics, plus metrics of the aggregated forecast | `results/PEMS07M/summary.csv` |
| MAE / RMSE / MAPE / MedAE / GMAE for every horizon step 1–288, every run | `results/PEMS07M/per_horizon.csv` |

Rebuild the comparison tables at any time:

```bash
python analysis/compare.py --dataset PEMS07M
```

Each run's log also prints their overall values, as `Median MAE` and `Geometric MAE` on the line with the window count. For older runs, `compare.py` computes them from the saved predictions, so no model needs rerunning. Both describe the typical error and are little affected by a few very large ones, unlike RMSE. In GMAE, errors smaller than float16 can resolve (about 0.016 at 60 mph) count as that size, since a single zero error would make the geometric mean 0.

The table printed at the end shows Mean / Median / Geometric MAE, Mean / Median / GM RMSE, MAPE and MAE_aggregated; the metrics per horizon are in the CSV files. Mean RMSE is the usual RMSE over all points. Median and GM RMSE are taken over the RMSE of each test window, because over single points they would equal the median and geometric MAE.

[docs/metrics.md](docs/metrics.md) explains windows, forecasts, every metric and the aggregation step by step, with a small worked example. [docs/experiment_setup.md](docs/experiment_setup.md) explains the data, pre-processing, split and model inputs, with figures. [docs/eda_pems07m.md](docs/eda_pems07m.md) analyses the PEMS07M data and compares the models with simple baselines.

`compare.py` checks that every run has identical test targets, so runs with a different split or window length are rejected rather than mixed in.

### Box plot of the absolute errors

```bash
python analysis/plot_ae_box.py --dataset PEMS07M
```

Draws one box per saved run, best mean MAE on top, and writes `ae_boxplot.png`, `.pdf` and `.csv` (the plotted numbers) to `results/PEMS07M/`. The box is the 25th–75th percentile, the line the median, the diamond the mean and the whiskers the 5th–95th percentile; larger errors are not drawn. Options: `--horizon 12` for one forecast step, `--runs CustomGNN PDFormer` for some runs only, `--every 10` for a quick look at every 10th test window. It needs `matplotlib` (`pip install "matplotlib>=3.10"`).

### Plots of the slides

```bash
python analysis/plot_slides.py --dataset PEMS07M --runs CustomGNN PDFormer
```

Writes the speed distribution, daily pattern, model groups, and MAE by sensor and by time to `results/PEMS07M/slides/`. `--runs` takes up to 3 runs with saved predictions. For ECity, use `--dataset ECity_speed`; the group plot then reads `results/ECity_speed/summary.csv`.

The group plot sorts the models by what sets the influence between sensors:

| Group | Influence between sensors | Models |
|---|---|---|
| GCN | fixed by the road graph | STGCN, TGCN, ASTGCN, STSGCN, CustomGCN |
| GNN | graph weights learned in training | AGCRN, MTGNN, MSDR, GWN, CustomGNN |
| Transformer | attention between sensors | PDFormer, STWA |
| Foundation (zero-shot) | pre-trained on other datasets, not trained here | OpenCity-plus, Chronos3-base |
| Foundation + ICL | OpenCity-plus, corrected with its past errors | ICL static, ICL rolling |

A GCN is also a GNN; the two are separated here by fixed against learned weights.

### Moving results between machines

`logs/`, `results/` and `model_weights/**/*.pth` are gitignored because they are large. To combine runs made on different machines, copy the run folders into one `results/PEMS07M/` and rerun `compare.py`. If you need only the numbers, `summary.csv` and `per_horizon.csv` are small enough to commit or share.

---

## 4. Add your own model or dataset

### A new model

1. Add `model/<Name>/<Name>.py` with an `nn.Module`. Its `forward(x, select_dataset)` takes `[B, 288, N, 1]` and returns `[B, 288, N, 1]`. Use `model/CustomGCN/` as a template.
2. Add `model/<Name>/args.py`, which reads `conf/<Name>/<Name>.conf`. If the model uses the road graph, load it with `lib/graph_utils.load_adjacency`.
3. Register the model in `model/Model.py` and `lib/Params_predictor.py`. One `elif` block in each.
4. Add a line to the registry in `run_all.sh` (`name|tags|Run.py arguments`), with the tag `new` so `TAGS=new` picks it up.

### A new dataset (e.g. an Indian city)

1. Put `data/<NAME>/<NAME>.npz` (key `data`, shape `[T, N]`) and `data/<NAME>/<NAME>_rn_adj.npy` (`[N, N]`) in place.
2. Add a branch in `load_st_dataset` in `lib/data_process.py` with the sampling interval, the weekday of the start date and holidays. Copy the `ECity` branch. **This is required:** without it, the default branch keeps only a March–April slice of the data. The number of sensors is read from the `.npz` automatically.
3. Run it: `DATASET=<NAME> TAGS=custom bash run_all.sh`. Results go to `results/<NAME>/`.

Zeros are treated as missing values by the masked metrics and by Chronos.

---

## 5. Troubleshooting

| Problem | Fix |
|---|---|
| `fastdtw` fails to build | `pip install --no-build-isolation fastdtw` (after numpy is installed) |
| `transformers`: *Could not import module 'PreTrainedModel'* | The system Pillow is too old: `pip install "pillow>=10"` |
| `Chronos weights not found in model_weights/Chronos/...` | Run `bash download_data.sh` |
| CUDA out of memory on Chronos | Lower `--chronos_batch_series`. 2048 fits Chronos-2/3 on a 24 GB card; Chronos-Bolt needs 512 |
| `torch.cuda.is_available()` is `False` | Reinstall torch from the CUDA index URL that matches `nvidia-smi` |
| The run uses every GPU | `run_all.sh` sets `CUDA_VISIBLE_DEVICES=$GPU`; when calling `Run.py` yourself, set it too |
| `No run matches TAGS=...` | See the valid names and tags with `LIST=1 bash run_all.sh` |

---

## Repository layout

```
run_all.sh              run the benchmark (tags / model selection)
download_data.sh        datasets + OpenCity + Chronos weights from Hugging Face
requirements.txt
model/Run.py            entry point (train / test / fine-tune one model)
model/Model.py          model registry
model/BasicTrainer.py   training loop, test loop, saves predictions
model/<Model>/          one folder per model (code + args.py)
conf/<Model>/           one config per model;  conf/general_conf/ for data and training settings
lib/                    data loading, metrics, graph helpers
analysis/compare.py     builds summary.csv and per_horizon.csv from saved predictions
analysis/plot_ae_box.py box plot of the absolute errors of every saved run
analysis/plot_slides.py plots of the slides: distribution, daily pattern, model groups, MAE by sensor and by time
docs/experiment_setup.md  data, pre-processing, split, model inputs and metrics, with figures
docs/eda_pems07m.md     exploratory analysis of PEMS07M and simple baselines (analysis/eda_pems07m.py, eda_checks.py)
docs/metrics.md         how the metrics are calculated, with a worked example
reports/, research_notes/   literature survey of traffic forecasting benchmarks
```

---

## Credits

The training framework, baselines, PEMS07M data and OpenCity checkpoints come from [OpenCity](https://github.com/HKUDS/OpenCity) (MIT licence, see `LICENSE`). Chronos models are by Amazon ([chronos-forecasting](https://github.com/amazon-science/chronos-forecasting), Apache-2.0).

```
@misc{li2024opencity,
      title={OpenCity: Open Spatio-Temporal Foundation Models for Traffic Prediction},
      author={Zhonghang Li and Long Xia and Lei Shi and Yong Xu and Dawei Yin and Chao Huang},
      year={2024},
      eprint={2408.10269},
      archivePrefix={arXiv}
}
```
