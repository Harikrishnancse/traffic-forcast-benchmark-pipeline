# Open-source benchmark frameworks and toolkits for spatio-temporal graph traffic forecasting (STGNN)

Notes compiled 2026-12-19. GitHub stars, licenses and push dates were read from the GitHub REST API on 2026-12-19. Repository internals (folder listings, configs, code) were checked against shallow clones of the default branches on the same date. Where a claim comes from a README or docs page, that page is cited.

Note on dataset naming, which matters for this project. **PEMS07** (883 sensors, traffic flow; used by ASTGCN, STSGCN and the BasicTS/TFB/tsl PEMS0X sets) and **PEMS07M / PeMSD7(M)** (228 sensors, traffic speed; the original STGCN dataset) are different datasets. Most toolkits bundle only one of them. LibCity lists both `PEMSD7` and `PEMSD7(M)` ([LibCity task_config.json](https://github.com/LibCity/Bigscity-LibCity/blob/master/libcity/config/task_config.json)). DL-Traff bundles PeMSD7(M) ([DL-Traff-Graph](https://github.com/deepkashiwa20/DL-Traff-Graph)). OpenCity ships PEMS07M ([OpenCity README](https://github.com/HKUDS/OpenCity)).

---

## Q1. Publication, problem domain, tasks and horizons

### Takeaway
Two kinds of framework exist. Traffic/ST-specific ones (BasicTS, LibCity, LargeST, STG4Traffic, DL-Traff, tsl, PyG-Temporal, OpenCity) default to short-horizon 12-step-in / 12-step-out forecasting on 5-minute sensor data. Generic multivariate time-series benchmarks (TFB, TSLib) target long-term forecasting and have no graph or adjacency input.

### Cited Findings
- **BasicTS / BasicTS+**
  - Paper: Shao et al., "Exploring progress in multivariate time series forecasting: Comprehensive benchmarking and heterogeneity analysis", IEEE TKDE vol. 37 no. 1 (2024), arXiv 2310.06119 — [BasicTS README](https://github.com/GestaltCogTeam/BasicTS)
  - Tasks: spatial-temporal forecasting (STF), long-term TS forecasting (LTSF), classification, imputation, and universal forecasting models (UFM) — [BasicTS README](https://github.com/GestaltCogTeam/BasicTS)
  - v1.0 released Oct 2025 (pip-installable, Taskflow/Callback architecture). Training of universal forecasting models on the BLAST corpus added May 2025 (KDD'25). Selective Learning (NeurIPS'25) added Oct 2025 — [BasicTS README](https://github.com/GestaltCogTeam/BasicTS)
- **LibCity**
  - Papers: ACM SIGSPATIAL 2021; full paper arXiv 2304.14343 (2023); EA&B paper arXiv 2308.12899 (2023), which covers 18 models on 20 datasets — [LibCity README](https://github.com/LibCity/Bigscity-LibCity)
  - Tasks: traffic state prediction (flow, speed, on-demand service, OD matrix, accidents), trajectory next-location, ETA, map matching, road-network representation learning — [LibCity README](https://github.com/LibCity/Bigscity-LibCity)
  - Default traffic state config: `input_window` 12, `output_window` 12 — [TrafficStatePointDataset.json](https://github.com/LibCity/Bigscity-LibCity/blob/master/libcity/config/data/TrafficStatePointDataset.json)
  - A MindSpore port (M-LibCity v0.1) was released 2024-04-12 — [LibCity README](https://github.com/LibCity/Bigscity-LibCity)
- **LargeST**
  - Paper: NeurIPS 2023 Datasets & Benchmarks track (arXiv 2306.08259) — [LargeST README](https://github.com/liuxu77/LargeST)
  - Task: large-scale traffic flow forecasting. CA has 8,600 sensors, with sub-datasets GLA, GBA and SD; uses 2019 data by default — [LargeST README](https://github.com/liuxu77/LargeST)
  - Defaults: `seq_length_x` 12, `seq_length_y` 12 — [generate_data_for_training.py](https://github.com/liuxu77/LargeST/blob/main/data/generate_data_for_training.py)
- **Torch Spatiotemporal (tsl)**
  - A library "built to accelerate research on neural spatiotemporal data processing methods, with a focus on Graph Neural Networks". It covers forecasting and imputation, with explicit handling of missing data and irregularities — [tsl README](https://github.com/TorchSpatiotemporal/tsl)
  - Traffic example defaults: `window: 12`, `horizon: 12`, `stride: 1` — [tsl examples/forecasting/config/traffic/default.yaml](https://github.com/TorchSpatiotemporal/tsl/tree/main/examples/forecasting/config/traffic)
- **PyTorch Geometric Temporal**
  - Paper: CIKM 2021. A dynamic/temporal extension of PyG — [PyG-Temporal README](https://github.com/benedekrozemberczki/pytorch_geometric_temporal)
  - Bundled datasets span epidemiology, sharing economy, energy and web traffic. It is a layer library rather than a fixed benchmark protocol — [PyG-Temporal README](https://github.com/benedekrozemberczki/pytorch_geometric_temporal)
- **STG4Traffic**
  - Paper: Luo et al., arXiv 2307.00495 (2023). A benchmark study of STGNNs for traffic speed (METR-LA, PEMS-BAY) and flow (PEMSD4, PEMSD8) — [STG4Traffic README](https://github.com/trainingl/STG4Traffic)
- **DL-Traff (Graph)**
  - Paper: CIKM 2021 Resource Track (Best Resource Paper runner-up), arXiv 2108.09091. Covers graph-based urban traffic; grid-based models are in a separate DL-Traff-Grid repo — [DL-Traff-Graph README](https://github.com/deepkashiwa20/DL-Traff-Graph)
- **TFB**
  - Paper: PVLDB vol. 17 (2024), nominated for Best Paper. Covers univariate and multivariate TS forecasting. TAB (anomaly detection) and TSFM-Bench (foundation models) were added June 2025 — [TFB README](https://github.com/decisionintelligence/TFB)
- **TSLib (Time-Series-Library)**
  - Covers 5 tasks: long/short-term forecasting, imputation, anomaly detection, classification. Papers: TimesNet (ICLR 2023) and survey/benchmark arXiv 2407.13278 (2024) — [TSLib README](https://github.com/thuml/Time-Series-Library)
- **OpenCity**
  - Paper: arXiv 2408.10269 (2024), a spatio-temporal foundation model for traffic prediction aimed at zero-shot generalization. Code, weights and datasets were released 2024-08-15 — [OpenCity README](https://github.com/HKUDS/OpenCity)
  - Ships its own baseline harness (STGCN, ASTGCN, GWN, MTGNN, AGCRN, STSGCN, TGCN, PDFormer, MSDR, ST_WA) runnable via `python Run.py -mode ori -model STGCN` — [OpenCity README](https://github.com/HKUDS/OpenCity)
- **UrbanFM / EvalST**
  - Paper: arXiv 2602.20677 (v1 24 Feb 2026). Claims EvalST is "the largest-scale urban spatio-temporal benchmark to date", with zero-shot evaluation across unseen cities. Its training corpus WorldST covers traffic flow and speed from more than 100 cities — [arXiv 2602.20677](https://arxiv.org/abs/2602.20677)
- **TopoST**
  - Paper: arXiv 2611.15440. Evaluates zero-shot transfer on the OpenCity benchmark (20 pre-training datasets, 6 held-out targets). Reruns UniST and UrbanFM, but copies OpenCity's numbers from its paper — [TopoST PDF](https://arxiv.org/pdf/2611.15440) (via search-result summary; not read in full)

### Inferences
- For a PEMS07/PEMS07M-referenced Indian benchmark with 12→12 short-horizon traffic forecasting, the domain-matched frameworks are BasicTS, LibCity, LargeST and tsl. STG4Traffic and DL-Traff are useful mainly as reference implementations, not as extensible platforms.
- TFB and TSLib are relevant only as sources of non-graph MTS baselines (iTransformer, PatchTST, DLinear) or TS foundation models. They have no notion of an adjacency matrix.

### Gaps
- I did not confirm EvalST's dataset list, model list or code availability; the arXiv abstract page does not give them.
- I did not read the TopoST paper beyond the search snippet.
- No Indian-traffic dataset was found in any surveyed toolkit (searched indirectly via dataset lists; not a dedicated search).

---

## Q2. Datasets bundled

### Takeaway
BasicTS covers PEMS03/04/07/08, METR-LA, PEMS-BAY and LargeST, but not PEMS07M. LibCity has the broadest coverage (39 traffic-state datasets, including both PEMSD7 and PEMSD7(M)). tsl auto-downloads PEMS03/04/07/08, METR-LA, PEMS-BAY and LargeST. OpenCity, LibCity and DL-Traff are the toolkits found to ship PEMS07M.

### Cited Findings
- **BasicTS**
  - Spatial-temporal: METR-LA, PEMS-BAY, PEMS03, PEMS04, PEMS07, PEMS08 — [BasicTS README](https://github.com/GestaltCogTeam/BasicTS)
  - Large-scale: CA, GBA, GLA, SD
  - LTSF: 10 datasets (ETT*, Electricity, Traffic, Weather, etc.)
  - Pre-training corpus: BLAST (about 20M series)
  - Sizes: PEMS07 is 883 nodes × 28,224 steps (2017-05-01 to 2017-08-31), split 6:2:2 — [BasicTS datasets/README.md](https://github.com/GestaltCogTeam/BasicTS/blob/master/datasets/README.md)
- **LibCity**: `traffic_state_pred` allows 39 datasets, including METR_LA, PEMS_BAY, PEMSD3, PEMSD4, PEMSD7, PEMSD8, PEMSD7(M), LOOP_SEATTLE, LOS_LOOP, Q_TRAFFIC, SZ_TAXI, NYC Bike/Taxi, TAXIBJ, BEIJING_SUBWAY, HZMETRO, SHMETRO, NYC_RISK, CHICAGO_RISK and others — [task_config.json](https://github.com/LibCity/Bigscity-LibCity/blob/master/libcity/config/task_config.json)
  - The README cites 52 datasets across all tasks — [LibCity README](https://github.com/LibCity/Bigscity-LibCity)
- **LargeST**: CA, GLA, GBA, SD. Raw flow data for 2017–2021 is hosted on Kaggle (h5), with sensor metadata (csv) and a road-distance adjacency (npy). Data license is CC BY-NC 4.0 — [LargeST README](https://github.com/liuxu77/LargeST)
- **tsl**: dataset classes for PeMS03/04/07/08 (`pems_benchmarks.py`), MetrLA, PemsBay, LargeST, AirQuality, Elergone, PvUS, Engrad, GPVAR synthetic, and MTS benchmarks — [tsl/datasets](https://github.com/TorchSpatiotemporal/tsl/tree/main/tsl/datasets)
- **STG4Traffic**: METR-LA, PEMS-BAY, PEMSD4, PEMSD8 — [STG4Traffic README](https://github.com/trainingl/STG4Traffic)
- **DL-Traff-Graph**: METR-LA, PeMS-BAY, PeMSD7(M) — [DL-Traff-Graph README](https://github.com/deepkashiwa20/DL-Traff-Graph)
- **OpenCity**: hosted on Hugging Face (`hkuds/OpenCity-dataset`). Covers traffic flow, taxi demand, bicycle trajectories and traffic speed. The README example evaluates on `dataset_use = ['PEMS07M']` — [OpenCity README](https://github.com/HKUDS/OpenCity)
- **TFB**: 27 multivariate datasets. PEMS03 and PEMS07 added in April 2025, used as plain multivariate series — [TFB README](https://github.com/decisionintelligence/TFB)
- **TSLib**: Autoformer-collection CSVs (ETT, Electricity, Traffic, Weather, etc.), M4, anomaly-detection and UEA datasets — [TSLib README](https://github.com/thuml/Time-Series-Library)
- **PyG-Temporal**: README names only domains; METR-LA/PEMS-BAY are not named there — [PyG-Temporal README](https://github.com/benedekrozemberczki/pytorch_geometric_temporal)

### Inferences
- If PEMS07M must stay the reference dataset, the only toolkits that run it out of the box are LibCity, OpenCity's harness and DL-Traff. In BasicTS or tsl it must be added as a custom dataset, which is straightforward (see Q4).

### Gaps
- PyG-Temporal's exact dataset list was not verified from its docs page.

---

## Q3. Model zoo coverage (STGNNs)

### Takeaway
LibCity (about 75 traffic-state models) and BasicTS (22 STF models plus 41 LTSF models, though see the caveat below) have the largest STGNN zoos. LargeST has 12, STG4Traffic about 18, DL-Traff 8 graph models, and tsl about 10 STGNN models plus temporal ones.

### Cited Findings
- **BasicTS**: 22 spatial-temporal baselines — STDN, HimNet, DFDGCN, STPGNN, BigST, STDMAE, STWave, STAEformer, MegaCRN, DGCRN, STID, STEP, D2STGNN, STNorm, STGODE, GTS, StemGNN, MTGNN, AGCRN, GWNet, STGCN, DCRNN. Also 41 LTSF models, 6 normalization methods and statistical/ML baselines — [BasicTS README](https://github.com/GestaltCogTeam/BasicTS)
  - **Caveat (verified 2026-12-19):** the master branch (v1.x) `src/basicts/models/` contains only two of those STF models, STID and StemGNN; the rest of the folder is LTSF models. The README's link to `./baselines` points to a folder absent on master. The full STGNN implementations (DCRNN, STGCN, GWNet, AGCRN, MTGNN, D2STGNN, STAEformer, etc.) plus ChronosBolt/TimeMoE/MOIRAI are in the `baselines/` folder of the **v0.5.8 branch** — [BasicTS v0.5.8 baselines (GitHub API listing)](https://github.com/GestaltCogTeam/BasicTS/tree/v0.5.8/baselines); [BasicTS master src/basicts/models](https://github.com/GestaltCogTeam/BasicTS/tree/master/src/basicts/models)
- **LibCity**: 75 models are allowed for `traffic_state_pred` — [task_config.json](https://github.com/LibCity/Bigscity-LibCity/blob/master/libcity/config/task_config.json)
  - Speed folder: DCRNN, STGCN, GWNET, MTGNN, GMAN, GTS, D2STGNN, STID, STAEformer, MegaCRN, TGCN, STTN, HGCN, TESTAM, etc. — [libcity/model/traffic_speed_prediction](https://github.com/LibCity/Bigscity-LibCity/tree/master/libcity/model/traffic_speed_prediction)
  - Flow folder: AGCRN, ASTGCN, MSTGCN, ASTGNN, DSTAGNN, STSGCN, STGODE, STGNCDE, PDFormer, STWave, STSSL, RGSL, FOGS, etc. — [libcity/model/traffic_flow_prediction](https://github.com/LibCity/Bigscity-LibCity/tree/master/libcity/model/traffic_flow_prediction)
  - The README says 74 models across 9 tasks — [LibCity README](https://github.com/LibCity/Bigscity-LibCity)
- **LargeST**: 12 baselines — HL, LSTM, DCRNN, AGCRN, STGCN, GWNET, ASTGCN, STTN, STGODE, DSTAGNN, DGCRN, D2STGNN — [LargeST README](https://github.com/liuxu77/LargeST)
- **tsl**: STGNN models AGCRN, DCRNN, EvolveGCN, GatedGN, GraphWaveNet, GRIN (imputation), GRU-GCN, RNN-GCN, SPIN (imputation), STCN. Temporal models RNN, TCN, Transformer, STID, linear/VAR — [tsl/nn/models](https://github.com/TorchSpatiotemporal/tsl/tree/main/tsl/nn/models)
- **PyG-Temporal**
  - Recurrent: DCRNN, GConvGRU, GConvLSTM, GC-LSTM, LRGCN, DyGrEncoder, EvolveGCN-H/O, T-GCN, A3T-GCN, AGCRN, MPNN-LSTM
  - Attention-based: STGCN, ASTGCN, MSTGCN, GMAN, MTGNN, 2S-AGCN, DNNTSP
  - These are layers, not full training scripts — [PyG-Temporal README](https://github.com/benedekrozemberczki/pytorch_geometric_temporal)
- **STG4Traffic**: 16 listed papers (STGCN, DCRNN, T-GCN, GWNET, ASTGCN, STSGCN, AGCRN, MTGNN, GMAN, GTS, STGODE, DGCRN, TrendGCN, GMSDR, RGSL, STG-NCDE). The repo folders also contain DAAGCN, DMSTGCN and MSTGCN — [STG4Traffic README](https://github.com/trainingl/STG4Traffic)
- **DL-Traff-Graph**: STGCN, DCRNN, GraphWaveNet, ASTGCN, GMAN, MTGNN, AGCRN, TGCN, plus HA, CopyLastSteps and LSTNet — [DL-Traff-Graph README](https://github.com/deepkashiwa20/DL-Traff-Graph)
- **OpenCity harness**: AGCRN, ASTGCN, GWN, MSDR, MTGNN, PDFormer, STGCN, STSGCN, ST_WA, TGCN, plus OpenCity — [OpenCity repo model/](https://github.com/HKUDS/OpenCity/tree/main/model)
- **TFB / TSLib**: no graph/STGNN models. TSLib lists MSGNet and TimeFilter (inter-series modelling) but no adjacency-based STGNN — [TSLib README](https://github.com/thuml/Time-Series-Library); [TFB README](https://github.com/decisionintelligence/TFB)

### Inferences
- GMAN is notably missing from BasicTS and LargeST but present in LibCity, STG4Traffic, DL-Traff and PyG-Temporal.
- ASTGCN is in LibCity, LargeST, OpenCity, STG4Traffic, DL-Traff and PyG-Temporal, but not in BasicTS.
- Anyone adopting BasicTS for STGNNs should pin v0.5.8 or port models into the v1 API. This is a material practical caveat.

### Gaps
- I did not verify whether BasicTS v1.x plans to port the remaining STGNNs; no roadmap statement was found.

---

## Q4. Adding a NEW dataset (format, config, missing data, non-5-min sampling, custom splits)

### Takeaway
BasicTS and tsl have the lightest path for a new sensor dataset: a numpy array or pandas DataFrame plus an adjacency, with frequency inferred or declared. LibCity needs conversion to its "atomic files" (.geo/.rel/.dyna + config.json) but explicitly supports arbitrary `time_intervals` and adjacency options. LargeST, STG4Traffic and DL-Traff need you to copy and edit per-dataset scripts.

### Cited Findings
- **BasicTS v0.5.x (legacy)**: each dataset is `datasets/NAME/{data.dat, desc.json}` (plus `adj_mx.pkl` for graphs). `data.dat` is a numpy memmap of shape [L, N, C], where C = target plus optional time-of-day/day-of-week/day-of-month/day-of-year features. `desc.json` holds domain, shape, number of nodes, whether a prior graph exists, input/output lengths, train/val/test ratios, per-channel normalization, re-normalization at evaluation, metrics and "handling of outliers". Reference preprocessing scripts are in `scripts/data_preparation/` — [BasicTS v0.5.8 tutorial/dataset_design.md](https://github.com/GestaltCogTeam/BasicTS/blob/v0.5.8/tutorial/dataset_design.md)
- **BasicTS v1.x**: "data decoupling". Inherit `BasicTSDataset`, implement `__getitem__`/`__len__` returning `inputs` [B, L_in, N], `targets` and optional `inputs_timestamps`/`targets_timestamps`, override the `data` property for scaler fitting, and set `dataset_type`/`dataset_params` in the config. Configs carry `null_val` (default NaN) and `norm_each_channel` — [BasicTS docs/dataset_design.md](https://github.com/GestaltCogTeam/BasicTS/blob/master/docs/dataset_design.md); [src/basicts/configs/tsf_config.py](https://github.com/GestaltCogTeam/BasicTS/blob/master/src/basicts/configs/tsf_config.py)
- **LibCity**: atomic files.
  - `.geo` holds `geo_id`, `type`, `coordinates` in GeoJSON.
  - `.rel` holds `rel_id`, `type`, `origin_id`, `destination_id` plus a weight column.
  - `.dyna` holds `dyna_id`, `type`, `time` (ISO-8601), `entity_id` plus value columns.
  - `.ext` is optional external data such as weather.
  - `config.json` `info` sets `time_intervals` (seconds), `data_col`, `weight_col`, `output_dim`, plus adjacency options `set_weight_link_or_dist`, `calculate_weight_adj`, `weight_adj_epsilon`.
  - Steps: create .geo/.rel/.dyna, write config.json, set info fields — [LibCity atomic files docs](https://bigscity-libcity-docs.readthedocs.io/en/latest/user_guide/data/atomic_files.html)
  - Note: the docs page itself shows both `time_intervals` and `time_interval` spellings — same source.
  - Default splits are `train_rate` 0.7 and `eval_rate` 0.1, overridable per run — [TrafficStatePointDataset.json](https://github.com/LibCity/Bigscity-LibCity/blob/master/libcity/config/data/TrafficStatePointDataset.json)
- **LargeST**
  - Data: raw h5 (time × sensors) → notebook cleaning → `generate_data_for_training.py --dataset X --years 2019`. The script builds tod/dow features from the DataFrame index and hard-codes a 0.6/0.2/0.2 chronological split — [generate_data_for_training.py](https://github.com/liuxu77/LargeST/blob/main/data/generate_data_for_training.py)
  - Adjacency: a road-distance `.npy` file — [LargeST README](https://github.com/liuxu77/LargeST)
- **tsl**
  - Datasets subclass `DatetimeDataset` (pandas-indexed). `get_connectivity(method='binary', include_self=False, layout='edge_index')` builds the graph, and `get_splitter(val_len=0.2, test_len=0.2)` makes the split; both are configurable from Hydra YAML — [tsl traffic dataset config](https://github.com/TorchSpatiotemporal/tsl/tree/main/examples/forecasting/config/traffic/dataset); [run_traffic_experiment.py](https://github.com/TorchSpatiotemporal/tsl/blob/main/examples/forecasting/run_traffic_experiment.py)
  - The README advertises built-in resampling, scaling, and handling of missing data and irregular sampling — [tsl README](https://github.com/TorchSpatiotemporal/tsl)
- **STG4Traffic**: datasets live in `TrafficFlow/data` or `TrafficSpeed/data`, with per-dataset `.conf` files per model (`Dataset_ModelName.conf`) — [STG4Traffic README](https://github.com/trainingl/STG4Traffic)
- **DL-Traff**: one folder per dataset (`workMETRLA`, `workPEMSBAY`, `workPEMSD7M`), each with `parameter.py` and per-model `parameter_X.py`/`pred_X.py`. A new dataset means cloning a work folder — [DL-Traff-Graph README](https://github.com/deepkashiwa20/DL-Traff-Graph)
- **TFB / TSLib**: CSV-based (TSLib passes e.g. `ETTh1.csv`; TFB places preprocessed files in `./dataset`). No adjacency input — [TSLib README](https://github.com/thuml/Time-Series-Library); [TFB README](https://github.com/decisionintelligence/TFB)

### Inferences
- For Indian data with possibly non-5-minute sampling, such as 15-minute aggregates from Indian city ATCS or Google-derived speeds:
  - LibCity (`time_intervals`) and tsl (pandas DatetimeIndex with resampling) handle the frequency natively.
  - In BasicTS the frequency only matters through timestamp features (time-of-day resolution, `steps_per_day`-like settings in data preparation). A custom preprocessing script is needed.
  - LargeST's tod/dow generation also derives from the DataFrame index, so it would adapt if the index is correct.
- Missing data: BasicTS (`null_val`, masks), LargeST (null_val-based masked metrics) and tsl (explicit masks) all handle it at the metric/loss level; imputation of inputs is the user's job, except in tsl, which ships imputation models (GRIN, SPIN).

### Gaps
- I did not read BasicTS's data-preparation scripts to confirm exactly how `steps_per_day` or frequency is declared in v1.x.

---

## Q5. Adding a NEW model: interface and effort

### Takeaway
All the platform-style toolkits use a "model file + config + register" pattern, which is usually a few hours of work if the model already runs on PEMS-style tensors.
- **BasicTS v1:** least boilerplate. `forward(inputs, ...)` with keyword-matched arguments and a dataclass config.
- **LibCity:** more ceremony. Subclass `AbstractTrafficStateModel` implementing `predict`/`calculate_loss`, register in `__init__.py`, edit `task_config.json`, and add a JSON config.
- **LargeST:** subclass `BaseModel`, optionally a custom engine, and write a `main.py`.
- **tsl:** subclass `BaseModel` with `forward(x, edge_index, edge_weight, ...)` plus a Hydra YAML.

### Cited Findings
- **BasicTS v1**
  - Models are built from a config dataclass inheriting `BasicTSModelConfig`.
  - `forward` takes any subset of `inputs, targets, inputs_timestamps, targets_timestamps, inputs_mask, targets_mask, epoch, step`, matched by name. Extra inputs such as an adjacency or a flag can be injected via the Dataset `__getitem__` or `Taskflow.preprocess` — [BasicTS docs/model_design.md](https://github.com/GestaltCogTeam/BasicTS/blob/master/docs/model_design.md)
  - The README claims training or evaluation in "three lines of Python code" for v1.0 — [BasicTS 1.0.0 release notes](https://github.com/GestaltCogTeam/BasicTS/blob/master/docs/version/BasicTS%201.0.0.md)
- **LibCity**
  - Steps: inherit `AbstractTrafficStateModel`; `__init__(config, data_feature)` reads `num_nodes`, `feature_dim`, `scaler` and `adj_mx` from `data_feature`; implement `forward`, `predict(batch)` and `calculate_loss(batch)`, using e.g. `loss.masked_mae_torch`.
  - Batch keys are `batch['X']` and `batch['y']`.
  - Registration: add the model to the task folder's `__init__.py`, add it to `allowed_model` in `task_config.json`, and create `config/model/traffic_state_pred/NewModel.json`. Class name, file name and config name must match.
  - Run with `python run_model.py --task traffic_state_pred --model NewModel --dataset X` — [LibCity add_model tutorial](https://bigscity-libcity-docs.readthedocs.io/en/latest/tutorial/add_model.html)
- **LargeST**: "Evaluate Your Model in Three Steps": put the model in `src/models` inheriting `BaseModel`, optionally add an engine in `src/engines`, then create `experiments/your_model/main.py` — [LargeST README](https://github.com/liuxu77/LargeST)
- **tsl**
  - `BaseModel` provides argparse/Hydra integration, a `return_type` (Tensor/list/dict) and a `can_be_compiled` flag — [tsl base_model.py](https://github.com/TorchSpatiotemporal/tsl/blob/main/tsl/nn/models/base_model.py)
  - Models are selected by Hydra YAML in `config/traffic/model/*.yaml` — [tsl traffic model configs](https://github.com/TorchSpatiotemporal/tsl/tree/main/examples/forecasting/config/traffic/model)
- **STG4Traffic**: create `model/ModelName/modelname.py` plus `ModelName_Config.py`, `ModelName_Trainer.py`, `ModelName_Main.py` and `Dataset_ModelName.conf`. Essentially a per-model trainer, which is copy-paste heavy — [STG4Traffic README](https://github.com/trainingl/STG4Traffic)
- **TSLib**: add the file to `./models`; registration goes through `exp/exp_basic.py` and `models/__init__.py`, plus scripts in `./scripts` — [TSLib README](https://github.com/thuml/Time-Series-Library)
- **TFB**: baselines live under `ts_benchmark/baselines`, with a "develop your own method" tutorial — [TFB README](https://github.com/decisionintelligence/TFB)
- **PyG-Temporal**: models are PyG-style layers taking `(X, edge_index, edge_weight)` over snapshot iterators. Users write their own training loop — [PyG-Temporal README](https://github.com/benedekrozemberczki/pytorch_geometric_temporal)

### Inferences
- Effort ranking for porting an existing STGNN (lowest to highest): BasicTS v1 ≈ tsl < LargeST < LibCity < STG4Traffic ≈ DL-Traff. This is my judgement from the interface descriptions above, not a measured figure.
- For foundation models with non-standard I/O (prompting, variable node sets, patching), BasicTS v1's name-matched forward plus Taskflow hooks is the most flexible documented mechanism. LibCity's fixed `batch['X']` and `batch['y']` with `data_feature` also works but assumes fixed `num_nodes` per dataset.

### Gaps
- No published time-to-integrate measurements exist; the effort figures are inferred.

---

## Q6. Support for spatio-temporal foundation models / pretrained models (zero-shot, fine-tune)

### Takeaway
No mainstream STGNN toolkit natively provides a graph-aware spatio-temporal foundation model (STFM/GFM) with zero-shot and fine-tune workflows. BasicTS is the only one with first-class universal TS foundation models (TimeMoE, ChronosBolt, MOIRAI) and a pre-training corpus (BLAST); these are channel-independent, not graph-aware. OpenCity, UniST and UrbanFM ship their own separate harnesses.

### Cited Findings
- **BasicTS**: 3 universal forecasting models (TimeMoE, ChronosBolt, MOIRAI inference-only) and training of universal models on BLAST (KDD'25). It also includes pre-training-based STGNNs STEP (KDD'22) and STDMAE (IJCAI'24) — [BasicTS README](https://github.com/GestaltCogTeam/BasicTS)
- **TSLib**: zero-shot forecasting for large TS models added Nov 2025 (Chronos-2, TiRex, Sundial, Time-MoE, Toto, Chronos, Moirai, TimesFM). Maintainers announced limited bandwidth in April 2026 — [TSLib README](https://github.com/thuml/Time-Series-Library)
- **TFB**: foundation models are evaluated in a separate TSFM-Bench (June 2025) — [TFB README](https://github.com/decisionintelligence/TFB)
- **OpenCity**: pre-trained weights for zero-shot evaluation, plus a baseline harness in `ori` mode, i.e. full-shot training — [OpenCity README](https://github.com/HKUDS/OpenCity)
- **LibCity, LargeST, tsl, PyG-Temporal, STG4Traffic, DL-Traff**: no foundation-model or pretrained-checkpoint workflow is mentioned in their READMEs or docs — [LibCity README](https://github.com/LibCity/Bigscity-LibCity); [LargeST README](https://github.com/liuxu77/LargeST); [tsl README](https://github.com/TorchSpatiotemporal/tsl); [PyG-Temporal README](https://github.com/benedekrozemberczki/pytorch_geometric_temporal)
- **Surveys and benchmarks**: the 2025 STFM vision paper groups UniST, OpenCity and UrbanGPT as transportation STFMs — [arXiv 2501.09045](https://arxiv.org/pdf/2501.09045)
  - UniST (arXiv 2402.11838) uses grid data, so it does not suit sensor graphs directly — [UniST](https://arxiv.org/pdf/2402.11838)

### Inferences
- To compare STGNNs, STFMs (OpenCity, UniST-type) and TS foundation models in one benchmark, the practical route is a BasicTS-v1-style runner with custom wrappers that call STFM checkpoints. Two run modes would be needed: zero-shot (no training) and fine-tune.
- Alternatively, keep a thin project-specific harness (as the current repo does with OpenCity) and adopt a toolkit's data format and metric definitions for comparability.

### Gaps
- I did not verify whether any toolkit has merged OpenCity, UniST, UrbanGPT or UrbanFM as a baseline.

---

## Q7. Evaluation protocol: splits, metrics, null handling, horizon reporting

### Takeaway
The de-facto protocol is chronological splits — 6:2:2 for PEMS0X flow, 7:1:2 for METR-LA/PEMS-BAY speed — with 12→12 steps and masked MAE/RMSE/MAPE (null value 0 or NaN) reported at horizons 3, 6 and 12 (15, 30, 60 minutes). BasicTS, LargeST, tsl, STG4Traffic and LibCity all follow or allow this. LibCity's default split of 0.7/0.1 differs for PEMS flow, and it offers both masked and unmasked metrics.

### Cited Findings
- **BasicTS**
  - PEMS0X split 6:2:2; METR-LA 7:1:2 — [BasicTS datasets/README.md](https://github.com/GestaltCogTeam/BasicTS/blob/master/datasets/README.md)
  - Metrics: MAE, MSE, RMSE, MAPE and WAPE with an optional `targets_mask` "to mask missing values". RMSE uses a dedicated meter to avoid incorrect incremental averaging — [BasicTS docs/metrics_design.md](https://github.com/GestaltCogTeam/BasicTS/blob/master/docs/metrics_design.md)
  - Release notes for v1.0 mention a fix for "incorrect calculation of training and evaluation metrics" — [BasicTS 1.0.0 notes](https://github.com/GestaltCogTeam/BasicTS/blob/master/docs/version/BasicTS%201.0.0.md)
- **LibCity**
  - Evaluator metrics: MAE, MAPE, MSE, RMSE, masked_MAE, masked_MAPE, masked_MSE, masked_RMSE, R2 and EVAR — [TrafficStateEvaluator.json](https://github.com/LibCity/Bigscity-LibCity/blob/master/libcity/config/evaluator/TrafficStateEvaluator.json)
  - Default split 0.7/0.1/0.2 — [TrafficStatePointDataset.json](https://github.com/LibCity/Bigscity-LibCity/blob/master/libcity/config/data/TrafficStatePointDataset.json)
- **LargeST**: split 0.6/0.2/0.2; `masked_mae`, `masked_mse`, `masked_rmse` and `masked_mape` with a `null_val` (NaN or a value) — [generate_data_for_training.py](https://github.com/liuxu77/LargeST/blob/main/data/generate_data_for_training.py); [src/utils/metrics.py](https://github.com/liuxu77/LargeST/blob/main/src/utils/metrics.py)
- **tsl**: loss is `MaskedMAE`; metrics are MaskedMAE, MaskedMSE and MaskedMAPE, plus `mae_at_15`, `mae_at_30` and `mae_at_60` (steps 3, 6, 12). PEMS split `val_len` 0.2, `test_len` 0.2 — [run_traffic_experiment.py](https://github.com/TorchSpatiotemporal/tsl/blob/main/examples/forecasting/run_traffic_experiment.py); [_pems_traffic.yaml](https://github.com/TorchSpatiotemporal/tsl/tree/main/examples/forecasting/config/traffic/dataset)
- **STG4Traffic**: speed 7:1:2, flow 6:2:2; early stopping within 15–20 epochs or a 100-epoch cap — [STG4Traffic README](https://github.com/trainingl/STG4Traffic)
- **DL-Traff**: all models share the same data processing, hyperparameters and environment for comparability; the authors caveat that models may not fully converge — [DL-Traff-Graph README](https://github.com/deepkashiwa20/DL-Traff-Graph)
- **TFB**: rolling-forecast evaluation; avoids the "drop-last" batch trick, which it argues is unfair — [TFB README](https://github.com/decisionintelligence/TFB)

### Inferences
- An Indian benchmark should pin these settings explicitly in its own config, because defaults differ between toolkits (LibCity 7:1:2 vs BasicTS/LargeST/tsl 6:2:2 for flow):
  - split ratio
  - null_val (0 vs NaN)
  - whether metrics are computed on inverse-scaled values
  - horizon steps reported, which depend on sampling (at 15-minute sampling, steps 1/2/4 correspond to 15/30/60 minutes)
- Fixing the test-batch drop_last behaviour (TFB's point) matters for fair comparison.

### Gaps
- I did not verify LibCity's default `null_val` for masked metrics or its horizon-wise reporting mode.

---

## Q8. License, popularity, release and maintenance (as of 2026-12-19)

### Takeaway
BasicTS, tsl, TFB and PyG-Temporal are actively maintained in 2026. LibCity's main repo has had no push since Dec 2024 and no release since v0.3 (Apr 2022). LargeST (Nov 2023) and DL-Traff (Aug 2022) are frozen research artefacts. TSLib is popular but entering low-maintenance mode. STG4Traffic has no license file.

### Cited Findings (GitHub API, retrieved 2026-12-19)

| Repo | Stars | License | Last push | Latest GitHub release |
|---|---|---|---|---|
| GestaltCogTeam/BasicTS | 1,849 | Apache-2.0 | 2026-11-03 | v1.1.0 (2025-12-19) |
| LibCity/Bigscity-LibCity | 1,181 | Apache-2.0 | 2024-12-18 | v0.3 (2022-04-27) |
| liuxu77/LargeST | 301 | MIT (code); data CC BY-NC 4.0 | 2023-11-01 | none |
| TorchSpatiotemporal/tsl | 395 | MIT | 2026-11-23 | v0.9.5 (2024-07-18) on GitHub; README now targets Python 3.10–3.14 |
| benedekrozemberczki/pytorch_geometric_temporal | 3,001 | MIT | 2026-05-30 | 0.56.0 (2025-03-28) |
| trainingl/STG4Traffic | 86 | none declared | 2025-07-19 | none |
| decisionintelligence/TFB | 1,775 | MIT | 2026-10-08 | none |
| thuml/Time-Series-Library | 13,176 | MIT | 2026-04-18 | none |
| deepkashiwa20/DL-Traff-Graph | 183 | MIT | 2022-08-23 | none |
| HKUDS/OpenCity | 190 | MIT | 2026-04-03 | none |

Sources:
- Repo metadata: the GitHub REST API (`api.github.com/repos/<owner>/<repo>`) and the `/releases/latest` endpoint, queried 2026-12-19
- LargeST data license — [LargeST README](https://github.com/liuxu77/LargeST)
- TSLib maintenance notice (2026.04: limited bandwidth, no active feature additions) — [TSLib README](https://github.com/thuml/Time-Series-Library)
- BasicTS branches: `release/v1.0.0`–`v1.1.0`, `v0.5.8`, `dev/BLAST`, `dev/next_generation`, from `git ls-remote` on [BasicTS](https://github.com/GestaltCogTeam/BasicTS)

### Inferences
- For a reusable, extensible benchmark to be maintained over a PhD timeline, the best-maintained graph-capable bases are BasicTS (largest STGNN zoo, foundation-model hooks, v1 API, but STGNNs only in the v0.5.8 branch) and tsl (cleanest GNN abstractions, good missing-data and resampling support, smaller zoo).
- LibCity has the widest model and dataset zoo, and is the only one that ships PEMS07M ready to use. Its stagnant main-repo activity is a risk.

### Gaps
- PyPI release dates for `torch-spatiotemporal` and `basicts` were not checked; GitHub releases may lag PyPI.
- Star counts change daily.

---

## Summary comparison table (for the report writer)

| Framework | Venue/year | Domain | PEMS07 / PEMS07M | STGNN zoo | Add dataset | Add model | Foundation models | Default split / metrics | Maintenance |
|---|---|---|---|---|---|---|---|---|---|
| BasicTS (+) | TKDE 2024 | STF, LTSF, cls, imput., UFM | PEMS07 yes / 07M no | 22 STF (v0.5.8 branch); 41 LTSF | memmap [L,N,C] + desc.json (v0.5) or a custom `BasicTSDataset` (v1) | Config dataclass + name-matched `forward` | TimeMoE, ChronosBolt, MOIRAI; BLAST pretraining; STEP/STDMAE | 6:2:2 (PEMS), masked MAE/RMSE/MAPE | Active (v1.1.0, Dec 2025; push Nov 2026) |
| LibCity | SIGSPATIAL 2021; arXiv 2023 | 9 urban tasks | PEMSD7 and PEMSD7(M) yes | about 75 traffic-state models | Atomic files .geo/.rel/.dyna + config.json (`time_intervals`) | Subclass + `__init__` + task_config + JSON | None | 7:1:2 default; masked and unmasked metrics | Stale (push Dec 2024) |
| LargeST | NeurIPS 2023 D&B | Large-scale flow | No (CA/GLA/GBA/SD) | 12 | h5 + script, fixed 6:2:2 | BaseModel + engine + main.py | None | 6:2:2, masked metrics | Frozen (2023) |
| tsl | Library (no single benchmark paper found) | ST forecasting and imputation | PEMS07 yes / 07M no | about 10 STGNN + temporal | DatetimeDataset + connectivity, Hydra | BaseModel + YAML | None | 0.2/0.2 val/test; MaskedMAE at 15/30/60 min | Active (push Nov 2026) |
| PyG-Temporal | CIKM 2021 | Temporal-graph layers | Not bundled | about 20 layers | Signal iterators | PyG layer | None | No fixed protocol | Moderate (push May 2026) |
| STG4Traffic | arXiv 2023 | Speed and flow | No | about 18 | Per-dataset .conf | Per-model trainer files | None | 7:1:2 / 6:2:2 | Low (push Jul 2025); no license |
| DL-Traff-Graph | CIKM 2021 Resource | Urban traffic (graph) | PeMSD7(M) yes | 8 | Clone a work folder | Copy pred_X.py | None | Shared settings | Frozen (2022) |
| TFB | PVLDB 2024 | Univariate/multivariate TSF | PEMS03/07 as MTS | 0 graph | CSV | baselines/ | Separate TSFM-Bench | Rolling evaluation | Active (Oct 2026) |
| TSLib | ICLR 2023 / arXiv 2024 | 5 TS tasks | No | 0 graph | CSV | models/ + exp_basic | Zero-shot TSFMs (Nov 2025) | LTSF protocol | Winding down (Apr 2026) |
| OpenCity | arXiv 2024 | STFM for traffic | PEMS07M yes | about 10 baselines | HF dataset format | Model dir + conf | OpenCity zero-shot / fine-tune | Own protocol | Low (push Apr 2026) |

Every cell is backed by the cited findings above.
