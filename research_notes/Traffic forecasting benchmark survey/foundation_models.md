# Foundation models (STFM, TSFM, GFM) for traffic forecasting: models, benchmarks and codebases

Scope: the foundation-model side of traffic-forecasting benchmarks. The question is which framework lets a researcher run classic STGNN baselines and foundation models (zero-shot and fine-tune) on a new dataset, with PEMS07/PEMS07M as the reference and Indian datasets added later.
Research date: Dec 2026. About 20 tool calls. Where a fact could not be verified from a primary source, it is listed under Gaps.

---

## Q1. Which spatio-temporal foundation models (STFMs) exist for traffic, and what are their pretraining data, horizons, zero-shot/fine-tune support, checkpoints and PEMS07(M) status?

### Takeaway
OpenCity (HKUDS) is the only mature STFM that does all of the following: it is pretrained on traffic sensor graphs, it explicitly holds PEMS07M out for zero-shot, it ships MIT-licensed checkpoints in three sizes, and it bundles 10 STGNN baselines in one repo. On PEMS07M, though, its zero-shot result (MAE 4.50) is beaten by a full-shot GWN (MAE 4.17), and it uses a long 288-to-288 step protocol rather than the classic 12-to-12. Most other STFMs (UniST, UrbanGPT, UrbanDiT) are grid/region-based, LLM-based, or lack released weights. The 2025-2026 entrants are FactoST (NeurIPS 2025), Damba-ST, UrbanFM/EvalST, TopoST and T2ST. They are the main candidates to compare against OpenCity.

### Cited Findings

**OpenCity (HKUDS; arXiv 2408.10269, Aug 2024; journal version ACM TIST 2025)**
- Pretraining datasets: CAD4, CAD7, CAD8, CAD12, PEMS04, PEMS08, NYC-TAXI, TrafficZZ, TrafficHZ, TrafficCD, TrafficJN, METR-LA, PEMS-BAY. In total that is 10,110 regions, 352,796 time points and about 151M observations — [OpenCity paper](https://arxiv.org/html/2408.10269)
- Zero-shot (held-out) datasets: CAD3, CAD5, **PEMS07M**, TrafficSH, CHI-TAXI, NYC-BIKE. Table 5 marks them as not used in pretraining, so **PEMS07M is genuinely held out (low leakage risk)**. Caution: the related CAD (Caltrans District) sets CAD4/7/8/12 are in pretraining, and PEMS07M is also from Caltrans District 7, which means a likely sensor/region overlap with CAD7. This is an inference; check the sensor IDs before claiming the setting is strictly zero-shot. — [OpenCity paper](https://arxiv.org/html/2408.10269)
- Horizon: input H = output F = 1 day = **288 steps at 5-min**, with patch length = stride = 12 (1 h). Sample rates in the corpus are 5, 10 and 30 min. The paper does not give H/F/patch settings for the 10/30-min data — [OpenCity paper](https://arxiv.org/html/2408.10269)
- Baselines: AGCRN, MSDR, ASTGCN, STWA, PDFormer, TGCN, STGCN, GWN, MTGNN, STSGCN. The baselines were given patch embedding so they could do long-term prediction — [OpenCity paper](https://arxiv.org/html/2408.10269)
- PEMS07M Table 1 (MAE/RMSE/MAPE): OpenCity-plus zero-shot 4.50/8.21/12.20%. Full-shot: GWN 4.17/7.84/11.46%, ASTGCN 4.39/8.21/12.58%, STGCN 4.44/8.37/12.59%, MTGNN 4.52/8.06/13.11%, TGCN 4.88/8.38/13.94%. Zero-shot OpenCity ranks about 4th of 11 on MAE. The extract did not include an AGCRN number — [OpenCity paper](https://arxiv.org/html/2408.10269)
- Sizes: mini 2M, base 5M, plus 26M parameters. Checkpoints are on Hugging Face (hkuds/OpenCity-Plus/Base/Mini). The license is MIT — [OpenCity paper](https://arxiv.org/html/2408.10269); [OpenCity GitHub](https://github.com/HKUDS/OpenCity)
- Repo: contains baseline folders for AGCRN, ASTGCN, GWN, MSDR, MTGNN, PDFormer, STGCN, STSGCN, ST_WA and TGCN. The repo does **not document how to add a new dataset**; it only says to download the OpenCity-dataset from HF and run generate_ca_data.py. The last dated README entry is 2024-08-21 — [OpenCity GitHub](https://github.com/HKUDS/OpenCity)
- The OpenCity line appeared as "Open Spatio-Temporal Foundation Models for Traffic Prediction" in ACM TIST (accepted Sept 2025) — [ACM DL](https://dl.acm.org/doi/10.1145/3773912)

**UniST (Tsinghua FIB-Lab; KDD 2024)**
- Accepted at KDD 2024. The pretraining example uses Crowd, Cellular, TaxiNYC, TaxiBike and TrafficSH (grid data). The repo's comparison table labels it "Grid/Graph", but the follow-up UniFlow is what extends UniST to both grid and graph, so its graph support is limited. PEMS07 is not mentioned. Horizons are configurable (`his_len`, `pred_len`; examples use 6/6). Zero-shot and few-shot are claimed. **Weights are "coming soon"** (not released) — [UniST GitHub](https://github.com/tsinghua-fib-lab/UniST)

**UrbanGPT (HKUDS; KDD 2024, pp. 5351-5362)**
- Instruction-tuned on NYC-taxi, NYC-bike and NYC-crime (80 NYC regions). Zero-shot targets are unseen NYC regions and CHI-taxi. Horizon 12→12. Sampling is 30 min (taxi/bike) or 1 day (crime). **No PEMS or sensor-graph datasets.** Built on Vicuna-7B. Baselines are AGCRN, DMVSTNET, ST-LSTM, ASTGCN, STWA, GWN, MTGNN, STSGCN, TGCN and STGCN — [UrbanGPT paper](https://arxiv.org/html/2403.00813v2)
- Checkpoints (Vicuna-7B-v1.5-16k based) and part of the eval data are on HF. The README warns of flash-attn/transformers version conflicts — [UrbanGPT search summary of GitHub](https://www.github.com/HKUDS/UrbanGPT)

**UrbanDiT (Tsinghua FIB-Lab; arXiv 2411.12164, 2024)**
- A diffusion-transformer "open-world urban ST foundation model". The official repo is tsinghua-fib-lab/UrbanDiT, and its README lists an MIT license — [UrbanDiT arXiv](https://arxiv.org/html/2411.12164v1); [UrbanDiT GitHub](https://github.com/tsinghua-fib-lab/UrbanDiT)

**Other pre-2025 pretrain/prompt STFMs (venues from the curated survey list)**
- STD-MAE: IJCAI 2024. GPT-ST: NeurIPS 2023. FlashST: ICML 2024. ST-LLM: MDM 2024 (ST-LLM+: TKDE 2025). UniST and UrbanGPT: KDD 2024. OpenCity and UrbanDiT: arXiv 2024 — [Awesome-Spatio-Temporal-Foundation-Models](https://github.com/LMissher/Awesome-Spatio-Temporal-Foundation-Models)
- FlashST (arXiv 2405.17898) is a prompt-tuning framework on top of STGNN backbones. A secondary summary reports MAE 2.59 / RMSE 5.25 on PEMS07(M) against PDFormer's 2.68, which suggests a 12-step protocol; this number is unverified from the primary source — [Liner summary](https://liner.com/review/flashst-simple-and-universal-prompttuning-framework-for-traffic-prediction)
- Strada-LLM (arXiv 2410.20856, a graph LLM) reports zero-shot results on PEMS07(M) and Brussels. Its long-horizon FlashST number (MAE 64.02) is far from the 2.59 above, which shows that PEMS07(M) numbers are not comparable across papers without matching the protocol — [Strada-LLM](https://arxiv.org/pdf/2410.20856)

**2025-2026 STFMs**
- FactoST (NeurIPS 2025, CityMind-Lab): decouples universal temporal pretraining from lightweight ST adaptation. Reports up to 46.4% MAE improvement over existing STFMs and the most top-2 ranks on unseen domains (4 first, 5 second) using only 13M pretraining points. Code is at github.com/CityMind-Lab/FactoST. FactoST-v2 (arXiv 2601.12083) adds arbitrary-length generalization — [NeurIPS 2025 paper](https://papers.nips.cc/paper_files/paper/2025/file/7fa2a1f2122a4dd76e6b9ac518cfce14-Paper-Conference.pdf); [FactoST-v2](https://arxiv.org/abs/2601.12083)
- FactoST's authors report that strong zero-shot ability comes from temporal rather than spatial modeling, and that joint ST pretraining does not improve zero-shot generalization (search-result summary of the paper) — [FactoST OpenReview](https://openreview.net/pdf/c2ab4117ab9633f3ce0f78066e781cb7111ec9aa.pdf)
- Damba-ST (arXiv 2506.18939, Mamba-based): PEMS07M MAE/RMSE/MAPE 4.53/8.33/12.57% vs OpenCity 4.50/8.21/12.20% and GWN 4.17/7.84. The authors note that GWN beats Damba-ST on CAD5 and PEMS07M because GWN was trained on those sets. The table snippets label this setting inconsistently (in-distribution vs zero-shot) — [Damba-ST](https://arxiv.org/html/2506.18939v3)
- UrbanFM + WorldST corpus + **EvalST benchmark** (Liang group, arXiv 2602.20677, Feb 2026; no venue yet). WorldST is a billion-scale corpus from 100+ cities, with PEMS listed as a source. **EvalST has 12 datasets: PEMS-03/04/07/08, OCC-Pairs, OCC-Hamburg, PEMS-BAY, METR-LA, Traffic-SH, Bike-NYC, Taxi-NYC and Tdrive-BJ.** Horizons are 12 (short) and 24 (long). Splits are chronological 6:2:2. Few-shot uses 10% of train and zero-shot is direct inference. Metrics are MAE/RMSE/MAPE, plus an imputation track. The 22 baselines include STAEformer, STID, D2STGNN, GWNET, TimesFM++, Moirai, Time-MoE, Chronos, FactoST and OpenCity. Reported gains are 39-70% over STFMs. The paper does not clearly say whether PEMS07 is in WorldST pretraining (an "Overlap" column is all "×" but undefined). No code or checkpoint link was found — [UrbanFM HTML](https://arxiv.org/html/2602.20677); [abs](https://arxiv.org/abs/2602.20677)
- TopoST (arXiv 2611.15440): topology-conditioned node specialization for urban STFMs — [TopoST](https://arxiv.org/pdf/2611.15440)
- T2ST (arXiv 2611.18199, Nov 2026): augments scarce ST data with auxiliary time series and a frozen TSFM, and claims that with 10% of ST data it can match full-data STFMs. Code is on anonymous 4open.science — [T2ST](https://arxiv.org/html/2611.18199)

### Inferences
- For an Indian-context benchmark referenced to PEMS07M, OpenCity is the only off-the-shelf STFM whose paper has a PEMS07M zero-shot row and a co-located STGNN baseline suite. Its 288→288 protocol differs from the classic 12→12 PEMS07 protocol (BasicTS/LargeST style), so the benchmark should report both.
- Zero-shot claims on PEMS07M are fragile because Caltrans D7 data (CAD7) is in OpenCity pretraining. Future STFMs (UrbanFM/WorldST) pull "PEMS" broadly, so any Indian benchmark should keep its own held-out cities to make zero-shot claims clean.
- PEMS07M numbers differ across papers by more than an order of magnitude because of protocol differences (horizon, flow vs speed). A reusable benchmark must pin the horizon, split, normalization and missing-value masking.

### Gaps
- STG-LLM ("How can LLMs understand ST data"), UniTime (WWW 2024) and GPT-ST/STD-MAE details (pretraining data, PEMS07 results) were not verified from primary sources in this pass. STD-MAE and GPT-ST are known to pretrain per-dataset (no cross-dataset zero-shot), but this was not confirmed here.
- AGCRN's PEMS07M number in OpenCity Table 1 was not extracted.
- Whether OpenCity's CAD7 overlaps PEMS07M sensors was not verified.
- UrbanFM code/weights availability is unknown.

---

## Q2. Which time-series foundation models (TSFMs) are used for traffic, and which benchmarks evaluate them?

### Takeaway
General TSFMs (Chronos/Chronos-Bolt, Moirai, TimesFM, Time-MoE, Moment, Lag-Llama, Timer) are channel-independent or have no graph input, but they are now standard zero-shot baselines in STFM papers (UrbanFM's EvalST includes TimesFM++, Moirai, Time-MoE and Chronos). BasicTS v1.0 is the only framework found that runs TSFMs (TimeMoE, ChronosBolt, MOIRAI inference) next to STGNNs (STGCN, GWNet, AGCRN, STID, STAEformer, D2STGNN, STDMAE) on PEMS07 in one pipeline. TSFM-only benchmarks (TSFM-Bench/FoundTS, ProbTS, GIFT-Eval, TFB) handle traffic only as long multivariate series without graphs.

### Cited Findings
- **BasicTS** (GestaltCogTeam): v1.0 released Oct 2025, Apache-2.0. It lists TimeMoE (ICLR'25), ChronosBolt and MOIRAI (inference only) under "Universal Forecasting Models". STGNN baselines include STGCN, GWNet, AGCRN, STID, STAEformer, D2STGNN, DCRNN, MTGNN, STWave and STDMAE. PEMS07 is included (883 nodes, 5-min, with graph); PEMS07M is not listed. It ships the **BLAST** pretraining corpus (20M series, length 4096; KDD'25) for training universal forecasting models (UFMs) — [BasicTS GitHub](https://github.com/GestaltCogTeam/BasicTS)
- BasicTS v1.0 new-dataset path: subclass `BasicTSDataset`, implement `__getitem__`/`__len__` returning `inputs` [B, L_in, N] and `targets` [B, L_out, N] plus optional timestamps, and set `dataset_type`/`dataset_params` in config. Storage format is free, and a memmap option is available — [BasicTS dataset_design.md](https://github.com/GestaltCogTeam/BasicTS/blob/master/docs/dataset_design.md)
- **TSFM-Bench** (decisionintelligence; arXiv 2410.11802, also known as FoundTS): supports Chronos, TimesFM, UniTS, Moment, TTM, GPT-2-based and CALF. Zero-/few-/full-shot is controlled via `is_train` and `sampling_rate`. Traffic data includes PEMS08 flow. No documented new-dataset or new-model guide — [TSFM-Bench GitHub](https://github.com/decisionintelligence/TSFM-Bench); [TSFM-Bench paper](https://arxiv.org/html/2410.11802.pdf)
- **GIFT-Eval**: 23 datasets, 7 domains (including transport with PEMS-BAY), 10 frequencies. One paper notes that seasonal-naive beats five open-source TSFMs under it (secondary) — [search summary citing GIFT-Eval users](https://arxiv.org/pdf/2509.22295)
- **ProbTS**: a probabilistic forecasting benchmark using CRPS. Its "Traffic" set is 862 Bay Area occupancy sensors at hourly frequency (secondary). LTSF, BasicTS+, TFB and ProbTS "differ in task taxonomies, splits, and leakage controls" (secondary) — [TempusBench](https://arxiv.org/html/2604.11529v1)
- STGNN vs TSFM head-to-head (BuildSys '25, arXiv 2511.05179). This is not traffic: it uses IoBT meteorological sensors with 25 nodes at 5-60 min. Moirai is best overall (e.g., MAE 0.932 vs GRU 2.98). Chronos is the most reliable univariate TSFM. TimesFM degrades at coarse sampling. T-GCN and GRUGCN stay competitive when tuned. Code is at github.com/UIUC-MONET-Projects/Benchmarking-Spatiotemporal-Forecast-Models — [arXiv 2511.05179](https://arxiv.org/html/2511.05179v2)
- Traffic-speed TSFM failure analysis (ICML 2026 workshop, arXiv 2606.18367): transition-regime (free-flow↔congested) MAE is about 11 mph vs about 3 mph overall, and 90% PI coverage drops to as low as 55%. The proposed bimodal mixture augmentation recovers coverage — [arXiv 2606.18367](https://arxiv.org/abs/2606.18367)
- A preprint tested Lag-Llama and Chronos zero-shot on traffic flow and argued that "true" STFMs do not yet exist (search summary; primary not opened) — [search result, Goodge & Ng position paper](https://arxiv.org/pdf/2501.09045)

### Inferences
- TSFMs are cheap zero-shot baselines that need no graph or adjacency. Adding them to an Indian benchmark is mostly a data-reshaping exercise (per-node univariate or multivariate series). Regime-stratified evaluation (congested vs free-flow) matters for Indian mixed traffic, which has frequent transitions.
- TSFM pretraining corpora (Chronos, Moirai/LOTSA, TimesFM, BLAST) likely include PEMS-derived series. Treat TSFM "zero-shot" on PEMS07 as potentially leaked. This is an inference: the corpora lists were not checked in this pass.

### Gaps
- Exact contents of the LOTSA (Moirai), Chronos and TimesFM corpora with respect to PEMS07 were not verified.
- TFB, ProbTS and GIFT-Eval venues and repos were not opened directly. Timer, Lag-Llama and Moment traffic results were not found.

---

## Q3. Are graph foundation models (GFMs) relevant, and does any benchmark evaluate GFMs on traffic?

### Takeaway
General GFMs (OpenGraph, AnyGraph from HKUDS; GraphAny, UniGraph) target node classification and link prediction on static graphs, not ST forecasting. No benchmark was found that evaluates them on traffic forecasting. In practice, "GFM for traffic" means STFMs with a graph/GNN component (OpenCity, ST-LLM+, Strada-LLM, TopoST).

### Cited Findings
- AnyGraph (ACL 2026 Findings): a unified GFM handling structure and feature heterogeneity. Evaluated on 38 graph datasets, with zero-shot accuracy scaling with model size. No traffic forecasting — [AnyGraph arXiv](https://arxiv.org/abs/2408.10700); [ACL Anthology](https://aclanthology.org/2026.findings-acl.44/); [GitHub](https://github.com/HKUDS/AnyGraph)
- OpenGraph: pretrained on generated graphs and tested zero-shot on real graphs. It recasts tasks as link prediction and is not traffic-specific — [OpenGraph](https://arxiv.org/html/2403.01121v2)
- OpenCity combines a Transformer with GNNs. ST-LLM+ (TKDE 2025) is a graph-enhanced LLM with few-/zero-shot traffic results. Strada-LLM is a graph LLM reporting PEMS07(M) zero-shot results — [search summary](https://arxiv.org/html/2408.10269); [Strada-LLM](https://arxiv.org/pdf/2410.20856)
- STFM surveys: Liang et al., "Foundation Models for Spatio-Temporal Data Science: A Tutorial and Survey" (arXiv 2503.13502, Mar 2025), which splits models into LLM-based vs pretrained FMs. "Unraveling STFMs via the Pipeline Lens" (arXiv 2506.01364, Jun 2025), with the companion Awesome-STFM list. Goodge & Ng, "STFMs: Vision, Challenges, and Opportunities" (arXiv 2501.09045), a position paper — [2503.13502](https://arxiv.org/html/2503.13502v1); [2506.01364](https://arxiv.org/html/2506.01364v1); [2501.09045](https://arxiv.org/html/2501.09045v2)

### Inferences
- For the "GFM" column of the benchmark, plugging in OpenGraph or AnyGraph would need a custom temporal head; they are not drop-in forecasters. Better options are graph-aware STFMs (OpenCity, FactoST, UrbanFM) as the GFM tier, with optional AnyGraph node embeddings as spatial features.

### Gaps
- GraphAny, UniGraph and the "Graph Foundation Models" surveys (Liu et al.; Mao et al.) were not opened. No traffic evaluation of them was found.
- No ST-specific GFM benchmark was found apart from EvalST (UrbanFM) and OpenCity's protocol.

---

## Q4. Which framework best supports STGNN baselines + STFM/TSFM (zero-shot and fine-tune) on a new dataset?

### Takeaway
No single framework covers all three tiers with a clean new-dataset API. **BasicTS v1.0** is the best extensible backbone: Apache-2.0, a documented dataset class API, STGNNs plus TimeMoE/ChronosBolt/Moirai, and PEMS07 built in. **OpenCity** adds the STFM zero-shot and fine-tune tier and PEMS07M, but has a weak new-dataset story. **EvalST** (UrbanFM) is the most comprehensive 2026 protocol (12 datasets including PEMS07, short and long horizons, zero/few/full-shot, STGNN + TSFM + STFM baselines), but no code was found.

### Comparison table (sourced facts; "?" = not verified)

| Framework / model | Type | Venue/yr | PEMS07 / PEMS07M | Horizon | Zero-shot / FT | Add new dataset | Checkpoints / license |
|---|---|---|---|---|---|---|---|
| OpenCity | STFM (Transformer+GNN) + 10 STGNN baselines | arXiv'24; TIST'25 | PEMS07M held out for zero-shot; CAD7 in pretrain | 288→288 (5-min) | ZS yes; FT ? (not documented) | Not documented | HF mini/base/plus; MIT |
| UniST | STFM (prompt, grid) | KDD'24 | No | configurable (6→6 example) | ZS/FS claimed | via data readme | weights "coming soon" |
| UrbanGPT | ST-LLM (Vicuna-7B) | KDD'24 | No (NYC/CHI regions) | 12→12 | ZS focus | ? | HF weights |
| UrbanDiT | Diffusion STFM | arXiv'24 | ? | ? | open-world | ? | MIT (repo) |
| FlashST | prompt-tuning over STGNN | ICML'24 | PEMS07(M) reported (secondary) | ? | FT/adapt | ? | ? |
| STD-MAE / GPT-ST | per-dataset pretraining | IJCAI'24 / NeurIPS'23 | STD-MAE in BasicTS | 12→12 (BasicTS) | no cross-dataset ZS (?) | via BasicTS | ? |
| FactoST(-v2) | STFM (temporal pretrain + ST adapt) | NeurIPS'25 | ? | arbitrary length (v2) | ZS + FS | ? | code CityMind-Lab |
| Damba-ST | Mamba STFM | arXiv'25 | PEMS07M 4.53 MAE | (OpenCity protocol) | ZS | ? | ? |
| UrbanFM / EvalST | STFM + benchmark | arXiv'26 | PEMS07 in EvalST; PEMS07M no | 12 & 24 | ZS / 10% FS / full | ? | none found |
| BasicTS v1.0 | Framework | (v1.0 Oct'25) | PEMS07 yes; PEMS07M no | configurable | TSFM ZS (Moirai inference); training | `BasicTSDataset` subclass | Apache-2.0 |
| TSFM-Bench (FoundTS) | TSFM benchmark | arXiv'24 | PEMS08 only | LTSF | ZS/FS/full | undocumented | ? |
| GIFT-Eval / ProbTS / TFB | TSFM / TS benchmarks | – | PEMS-BAY / traffic only | various | ZS | ? | ? |
| AnyGraph / OpenGraph | General GFM | ACL-F'26 / arXiv'24 | No traffic | n/a | ZS (graph tasks) | n/a | GitHub |

### Inferences
- A practical recipe: use BasicTS v1.0 as the harness (data API, STGNNs, TSFMs). Wrap OpenCity (and FactoST if weights are available) as BasicTS models, converting Indian data to the BasicTS [T, N, C] + adjacency format. Run two protocols, 12→12 (classic PEMS07) and 288→288 (OpenCity), with zero-shot / few-shot (10%) / full-shot tiers mirroring EvalST.

### Gaps
- Whether OpenCity supports fine-tuning out of the box (scripts) and handles 10/15-min sampling was not verified.
- No primary source on node-count limits for OpenCity or UrbanFM (OpenCity's largest held-out sets are a few hundred to about 1k nodes; unverified).
