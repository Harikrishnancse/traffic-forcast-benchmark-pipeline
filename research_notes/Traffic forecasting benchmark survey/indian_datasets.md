# Traffic Forecasting Datasets and Benchmarks for India and Other Developing-Country / Heterogeneous-Traffic Contexts

Scope: what exists for building an Indian-context traffic forecasting benchmark referenced against PEMS07 / PEMS07M. Research date: December 2026. Limit: about 15 tool calls, so several leads are listed under Gaps rather than verified.

## What Indian traffic datasets exist (size, sensors, sampling, availability, license)?

### Takeaway
I found no public Indian dataset like PEMS: none has fixed sensors, regular 5-minute sampling and a road graph. The usable sources are an archived Uber Movement zone-level speed dump (CC BY-NC 4.0, 2019, ward level, and the Uber Movement site has been gone since 1 Oct 2023), IISc AIM's CCTV image datasets (detection data, not time series), and a Kaggle "Bangalore Traffic Pulse" tabular dataset of unclear provenance. A PEMS07-style Indian benchmark will most likely have to be built from scratch, either from CCTV-derived counts or from probe speeds collected with Google or TomTom style traffic APIs.

### Cited Findings
**Uber Movement (India)**
- Uber Movement released data for 4 Indian cities (Delhi, Mumbai, Bengaluru, Hyderabad) in April 2018. It was built from anonymised Uber trips since 2016 — [Beebom](https://beebom.com/uber-movement-delhi-mumbai-bangalore-hyderabad); [Elets eGov](https://egov.eletsonline.com/2018/05/dr-hardeep-singh-puri-launches-uber-movement-in-delhi/)
- Uber's street-level "Movement Speeds" product covered only New York City, Seattle, Cincinnati, Nairobi and London, with no Indian city. For India only zone-to-zone travel times and speeds were available — [Uber newsroom: Movement street speeds](https://www.uber.com/us/en/newsroom/movement-street-speeds)
- Movement time series were downloadable as CSV under Creative Commons Attribution Non-Commercial terms — [TechCrunch 2017](https://techcrunch.com/2017/08/30/uber-movement-traffic-data-finally-makes-it-out-of-beta/)
- **Discontinued:** "this site is no longer available as of October 1, 2023" — [Zenodo 10479336](https://zenodo.org/records/10479336). Tutorial sites also mark Uber Movement data as discontinued — [QGIS Tutorials](http://www.qgistutorials.com/en/docs/3/travel_time_analysis.html); [Spatial Thoughts](https://spatialthoughts.com/2019/08/15/gis-in-the-browser/)
- **Surviving archive:** Zenodo record 10.5281/zenodo.10479336 has average travel speeds between wards or cells for Mumbai (hex cells), Delhi, Hyderabad, Bangalore and Kolkata (wards), with boundary files. It covers 2019-04 to 2019-12 in a 1.0 GB uber.zip under CC BY-NC 4.0. It was downloaded from movement.uber.com on 2020-07-03 by Akbar, Couture, Duranton and Storeygard, and published 10 Jan 2024 — [Zenodo](https://zenodo.org/records/10479336)

**IISc / AIM@IISc / CiSTUP (Bengaluru)**
- UVH-26 has 26,646 anonymised 1080p traffic images from about 2,800 Bengaluru CCTV cameras, with bounding-box annotations for Indian vehicle classes, released under CC BY 4.0 on Hugging Face — [IISc event page](https://www.iisc.ac.in/events/aim-iisc-announces-public-release-of-uvh-26-dataset-and-vision-models-for-indian-urban-traffic/); [arXiv 2511.02563](https://arxiv.org/html/2511.02563v1)
- BMD-45 is a vehicle-detection dataset from 3,679 operational CCTV cameras across Bengaluru — [Hugging Face iisc-aim/BMD-45](https://huggingface.co/datasets/iisc-aim/BMD-45)
- Both are image or detection data, not traffic time series. They matter because they show a city-scale CCTV network (about 2,800–3,700 cameras) that could be turned into per-camera count or flow series — same sources.
- An IISc CNI seminar on link speed estimation from monocular camera video feeds in Bangalore says its code and dataset were made available. I did not confirm where it is hosted or its license — [IISc CNI seminar 2020-11-10](https://cni.iisc.ac.in/seminars/2020-11-10/)
- An arXiv systems paper describes a Bengaluru neighbourhood testbed that ingests 100+ RTSP camera feeds, turns them into per-camera traffic flow summaries and feeds those to a GNN forecasting service. It is a system paper, not a released dataset — [arXiv 2603.05217](https://arxiv.org/html/2603.05217)
- A 2026 arXiv paper on camera-agnostic turning-movement counts says Bengaluru vehicle trajectory data with turning-movement-count annotations will be released in a separate publication. It was not yet public as far as I found — [arXiv 2607.10949](https://arxiv.org/pdf/2607.10949)

**Bengaluru Traffic Police (BTP): ASTraM / BATCS**
- ASTraM combines data from signals, CCTV, GPS feeds, incidents, accidents, enforcement systems, maps and several government agencies. According to project partner Arcadis, incidents are shared as an API that map providers can display — [Arcadis ASTraM case study](https://www.arcadis.com/en/projects/asia/india/transforming-bengaluru-traffic-with-the-astram-initiative/); [Elets eGov 2026](https://egov.eletsonline.com/2026/10/bengaluru-traffic-police-astram-mohua-award-data-driven-traffic-management/)
- BATCS (adaptive signal control) uses camera sensors at junction approaches and C-DAC's CoSiCoSt. It is deployed at about 165–169 junctions, with plans toward about 565, and is reported to cut travel time by 33% at Hudson Circle — [Indian Infrastructure 2026](https://indianinfrastructure.com/2026/04/06/smart-mobility-a-case-study-of-the-bengaluru-adaptive-traffic-control-system/); [Deccan Herald](https://www.deccanherald.com/india/karnataka/bengaluru/ai-powered-signals-in-bengaluru-reduce-travel-time-by-33-3226394)
- I found no public open-data API for BATCS junction volumes or ASTraM speed data. Access would probably need an MoU with BTP; this is an inference from the lack of any public portal.

**Kaggle / community datasets**
- "Bangalore's Traffic Pulse" (Kaggle, preethamgouda/banglore-city-traffic-dataset) is used by a 2025 *Scientific Reports* paper. It has 16 columns: traffic volume, average speed, travel time index, congestion level, road capacity utilisation, incidents, environmental impact, public transport usage, signal compliance, parking usage, pedestrian/cyclist counts, weather and roadwork. Its rows are per area, road and date. The paper does not state the license, node count, time span or sampling interval — [Sci Rep / PMC12638989](https://pmc.ncbi.nlm.nih.gov/articles/PMC12638989/)
- GitHub mirrors and student projects exist, such as a Bengaluru_Traffic CSV and an A3T-GCN "StreetFlow Live" demo on a 16-road network — [GitHub Charankumarreddy013](https://github.com/Charankumarreddy013/Bengaluru_Traffic/blob/main/Banglore_traffic_Dataset.csv); [GitHub anubhavmaurya22](https://github.com/anubhavmaurya22/real-time-traffic-congestion-prediction)
- One paper claims to use "openly accessible Indian datasets" including Delhi Traffic Police and Bangalore traffic data for CNN-BiLSTM flow prediction. I did not verify the details of those datasets — [ResearchGate CNN-BiLSTM](https://www.researchgate.net/publication/398758257_A_Deep_Learning_CNN-BiLSTM_Approach_for_Real-Time_Traffic_Flow_Prediction)
- One study maps Chandigarh traffic data into time × space matrices and uses CNN with LSTM or TCN. I did not verify the dataset's source or availability — [ResearchGate Chandigarh](https://www.researchgate.net/publication/377046590_Deep_Learning_Mechanism_for_Region_Based_Urban_Traffic_Flow_Forecasting)

### Inferences
- Bangalore Traffic Pulse has about 8,000 rows and daily per-area records, with no sensor IDs, coordinates or 5-minute resolution. It is not comparable to PEMS07 (883 sensors at 5-minute resolution, about 28k timesteps) and should not be used as the Indian reference benchmark. Its provenance could not be checked, and the Kaggle page did not render, so it may be synthetic.
- The Uber Movement India archive is static, covers 2019 only, is at ward or zone level (a zone graph, not a road graph) and is non-commercial. It could serve as a coarse zone-level auxiliary task, not as a PEMS07M analogue.
- The most realistic routes to a PEMS07M-like Indian dataset are:
  - (a) CCTV-derived per-camera counts in Bengaluru, using the IISc AIM camera network and UVH-26/BMD-45 detectors, which would need BTP or IISc data access;
  - (b) probe speeds polled on a fixed grid of road segments from a traffic API (Google Routes, TomTom, HERE or MapmyIndia/Mappls), which raises Terms of Service and redistribution limits;
  - (c) BTP ASTraM or BATCS data through a formal collaboration.

### Gaps
- I could not verify the Kaggle Bangalore Traffic Pulse page itself (license, provenance, synthetic or not); the page did not render.
- I did not search data.gov.in / OGD India, the Smart City portals (Pune, Surat, Bhubaneswar), the Delhi Traffic Police open data, MapmyIndia/Mappls traffic APIs, TomTom Move/Traffic Stats India coverage, or the India Driving Dataset (IDD, a perception dataset unrelated to forecasting) because of the tool budget. Their availability and licenses still need checking.
- I found no released IISc CiSTUP speed time-series dataset; the hosting of the camera link-speed dataset is unconfirmed.

## Published graph-based traffic forecasting work on Indian data and reported results

### Takeaway
Graph-based forecasting on Indian data is thin and methodologically weak. The visible papers use the small Kaggle Bangalore dataset, report non-standard metrics (RMSE on normalised values, plus classification accuracy and precision) and compare against few baselines. I found no Indian STGNN benchmark paper comparable to LargeST, BasicTS or LibCity.

### Cited Findings
- **GDAG-SCTT (Sci Rep 2025)**
  - Builds a Gaussian dual-adjacency graph (static adjacency plus a Gaussian-kernel dynamic adjacency, summed with a learnable weight), with GCN and multi-head attention for space and LSTM for time, on Bangalore Traffic Pulse using up to 8,000 samples.
  - Reported RMSE at 8,000 samples: GDAG-SCTT 0.0485, LT-GCN 0.0555, Traffexplainer 0.0545, STGCN 0.0765. No MAE is reported.
  - Internal inconsistencies: the abstract claims a 28% RMSE reduction while the text gives 12%, 16% and 50%, and the hardware descriptions conflict.
  - The authors say road topology, ramps and signals were not modelled.
  - [PMC12638989](https://pmc.ncbi.nlm.nih.gov/articles/PMC12638989/)
- **IJTDI 2025 (IIETA), "Real-Time Bengaluru City Traffic Congestion Prediction Using Deep Learning Models":** GCN + LSTM on Kaggle-sourced Bengaluru data with 16,705 records — [IIETA](https://iieta.org/journals/ijtdi/paper/10.18280/ijtdi.090315)
- **CNN-BiLSTM on Delhi Traffic Police and Bangalore data:** argues that most work targets developed-city data, while Indian traffic is heterogeneous (mixed vehicle types, irregular flow) — [ResearchGate](https://www.researchgate.net/publication/398758257_A_Deep_Learning_CNN-BiLSTM_Approach_for_Real-Time_Traffic_Flow_Prediction)
- **Indian highway short-term speed from UAV trajectory data (2025):** compares RF, CNN, RNN, LSTM and ARIMA. RF was best and LSTM second; this is not graph-based — [Springer IJCE 2025](https://link.springer.com/article/10.1007/s41062-025-02261-x)
- **Bengaluru edge–cloud camera network with GNN forecasting service:** a system demonstration with no standard benchmark metrics — [arXiv 2603.05217](https://arxiv.org/html/2603.05217)
- **Chennai mixed traffic (motorcycles, cars, buses, auto-rickshaws counted from video):** used to calibrate a self-driven particle model, not for forecasting — [arXiv 1805.05076](https://arxiv.org/pdf/1805.05076)

### Inferences
- There is a clear gap that the user's work can fill. No paper evaluates the standard STGNN suite (DCRNN, STGCN, GWNet, AGCRN, STID and similar) or spatio-temporal foundation models (OpenCity, UniST and similar) on a realistic Indian sensor or probe graph with PEMS-style protocols: 12→12 steps, MAE/RMSE/MAPE at horizons 3, 6 and 12, and a 6:2:2 or 7:1:2 split.
- Results from the existing Indian papers (normalised RMSE, accuracy) cannot be compared with PEMS07 numbers.

### Gaps
- I did not search IEEE ITSC, TRR, COMSNETS or CODS-COMAD proceedings directly; the search engine surfaced none. IIT Madras, IIT Bombay and IIT Delhi work on mixed-traffic speed prediction from bus GPS (for example Chennai MTC AVL data) is likely relevant but unverified here.

## Other developing-country / heterogeneous mixed-traffic datasets used in spatio-temporal forecasting

### Takeaway
The best-documented developing-region resources are Grab-Posisi (Singapore and Jakarta GPS trajectories), Uber Movement Speeds for Nairobi (now discontinued), Bangladesh studies built on Google Maps traffic-layer scraping or BRTA camera images, and Istanbul's IBB graph benchmark (2,451 sensors). None is a standard STGNN benchmark like PEMS.

### Cited Findings
- **Grab-Posisi:** 84K trajectories, more than 80M GPS pings and over 1M km, collected in April 2019 at 1-second sampling with speed per ping, covering Singapore and Jakarta. It is described as Southeast Asia's first comprehensive GPS trajectory dataset — [Grab Engineering](https://engineering.grab.com/grab-posisi); [ACM SIGSPATIAL workshop](https://dl.acm.org/doi/pdf/10.1145/3356995.3364536)
- **Uber Movement Speeds:** hourly street-segment speeds for Nairobi (alongside NYC, Seattle, Cincinnati and London). The product is now discontinued — [Uber newsroom](https://www.uber.com/us/en/newsroom/movement-street-speeds); [Zenodo note](https://zenodo.org/records/10479336)
- **"Modeling Traffic Congestion in Developing Countries using Google Maps Data"** (Pramanik et al., arXiv 2020)
  - Collects congestion data from the Google Maps traffic layer at minimal cost and models it with HA, SVR, SVR-Graph and ARIMA.
  - Finds weekday and weekend patterns differ a lot.
  - Motivation: loop detectors, RFID and GPS sensing are expensive and hard to scale in developing countries with many non-motorised vehicles.
  - The authors are Bangladesh-affiliated; the abstract does not name the city.
  - [arXiv 2011.02359](https://arxiv.org/abs/2011.02359)
- **Bangladesh gated GNN for traffic density forecasting:** a graph of about 100 locations with features from traffic images, using data from the Bangladesh Road Transport Authority — [arXiv 2310.17729](https://arxiv.org/pdf/2310.17729)
- **IBB Traffic Graph (Istanbul):** 2,451 sensors, released as a benchmark for speed, flow and travel time forecasting — [arXiv 2408.01016](https://arxiv.org/pdf/2408.01016)
- **Uber Movement speed data quality:** missing data is a recognised problem in this probe-based dataset — [Towards Data Science](https://towardsdatascience.com/analyzing-missing-data-problem-in-uber-movement-speed-data-208d7a126af5?gi=a94b33993c5c)

### Inferences
- Collecting Google traffic-layer data, as Pramanik et al. did, is a low-cost blueprint for India: colour-coded congestion levels per road segment, polled at a fixed interval and mapped onto an OSM graph. The target becomes ordinal congestion levels rather than speed in km/h, which changes how metrics are chosen.
- Grab-Posisi and IBB are useful as non-PEMS cross-city transfer sources that are closer in character to Asian mixed traffic, at least for Jakarta.

### Gaps
- I did not verify Nairobi-specific STGNN papers, Brazil (São Paulo or Rio GPS bus data), Chinese non-PEMS datasets (already well covered by LargeST and OpenCity source lists), or Dhaka-specific open datasets.

## How Indian traffic differs from PEMS, and what that means for benchmark design

### Takeaway
Indian urban traffic is mixed (two-wheelers, autos, buses, NMT), has weak lane discipline, few or no loop detectors, and relies on probe or camera sensing. Indian datasets will therefore be sparser, noisier, often coarser in time, and may lack a sensor-distance graph. A benchmark must provide masking, imputation and missing-aware metrics, and must build graphs from OSM road topology.

### Cited Findings
- Developing countries lack conventional sensing (loop detectors, RFID, speed sensors, GPS) because it is expensive to scale, and they have many non-motorised vehicles and pedestrians — [arXiv 2011.02359](https://arxiv.org/abs/2011.02359)
- Indian traffic is heterogeneous, with mixed vehicle types and irregular flow, which makes prediction harder — [ResearchGate CNN-BiLSTM](https://www.researchgate.net/publication/398758257_A_Deep_Learning_CNN-BiLSTM_Approach_for_Real-Time_Traffic_Flow_Prediction)
- Chennai mixed traffic includes motorcycles, cars, buses and auto-rickshaws, with disordered, non-lane-based flow — [arXiv 1805.05076](https://arxiv.org/pdf/1805.05076)
- The main Bengaluru sensing is CCTV: about 2,800–3,700 cameras, with BATCS cameras at about 169 junctions. Loop detectors are not mentioned — [IISc UVH-26](https://www.iisc.ac.in/events/aim-iisc-announces-public-release-of-uvh-26-dataset-and-vision-models-for-indian-urban-traffic/); [HF BMD-45](https://huggingface.co/datasets/iisc-aim/BMD-45); [Indian Infrastructure](https://indianinfrastructure.com/2026/04/06/smart-mobility-a-case-study-of-the-bengaluru-adaptive-traffic-control-system/)
- Probe datasets such as Uber Movement Speeds have substantial missing data — [Towards Data Science](https://towardsdatascience.com/analyzing-missing-data-problem-in-uber-movement-speed-data-208d7a126af5?gi=a94b33993c5c)
- GDAG-SCTT did not model road topology, ramps or signals. Its graph is built over samples or areas, not a road network — [PMC12638989](https://pmc.ncbi.nlm.nih.gov/articles/PMC12638989/)

### Inferences
- **Data schema:** use a PEMS-compatible core (N×T×C array with timestamps, an adjacency matrix and sensor metadata) and add a mask channel, a sensor-type field (loop, CCTV-count, probe-speed or congestion-level), vehicle-class channels for CCTV counts, and the native sampling interval. Resampling to 5 minutes should be optional, not assumed.
- **Graph construction:** offer the same graph-builder options across datasets:
  - OSM road-network shortest-path distance with a Gaussian kernel (the PEMS/METR-LA convention);
  - k-NN on coordinates;
  - learned or adaptive adjacency only (for models like GWNet and AGCRN when no topology exists).
- **Missing data:** report the missing rate per dataset. Compute MAE, RMSE and MAPE on observed entries only (masked metrics, as is standard for METR-LA zeros). Consider an imputation track.
- **Signalised arterials versus freeways:** PEMS07 is freeway data, while Indian city data is mostly signalised arterials with periodic queues. Expect weaker spatial smoothness and larger gains from temporal and periodic models. A PEMS07 versus Indian comparison should be framed as a domain shift, not as a like-for-like accuracy race.

### Gaps
- I found no published missing-rate statistics for any Indian traffic time series.
- I found no empirical study that quantifies how lane indiscipline affects STGNN accuracy.

## Recommendations from the literature on benchmark design for transfer (cross-city, few-shot, zero-shot)

### Takeaway
Cross-city few-shot methods (TPB, MTPB, TrafficTL, PTCC, pFedCTP, CAST-CKT) and spatio-temporal foundation models (OpenCity and follow-ups like TopoST) set out a protocol: pretrain on data-rich cities and evaluate on a data-scarce target under zero-shot, few-shot (for example 3 days of target data) and full-shot settings. An Indian city fits naturally as an unseen target with distribution shift. Univariate traffic-only inputs keep comparisons fair.

### Cited Findings
- **TPB (CIKM 2023):** pretrains a patch encoder on data-rich cities and clusters the outputs into a traffic pattern bank that a data-scarce city queries — [arXiv 2308.09727](https://arxiv.org/pdf/2308.09727)
- **MTPB (ACM TKDD/TIST 2025):** a multi-scale extension that targets cross-city few-shot univariate forecasting when the target city has minimal data — [arXiv 2402.00397](https://arxiv.org/pdf/2402.00397); [DOI 10.1145/3727622](https://doi.org/10.1145/3727622)
- **Other cross-city transfer methods:**
  - TrafficTL transfers from large to small cities via mutual information — [arXiv 2303.07184](https://arxiv.org/pdf/2303.07184)
  - PTCC does cross-city pretraining transfer — [ResearchGate](https://www.researchgate.net/publication/404017999_Cross-City_Pretraining_Transfer_Learning_Model_for_Traffic_Flow_Prediction)
  - CAST-CKT (2026 preprint) conditions on a city "chaos profile" for fast adaptation with little data — [arXiv 2602.05133](https://arxiv.org/html/2602.05133v1)
- **SFMGTL:** notes that data scarcity is ubiquitous in low-development and new districts — [arXiv 2302.11774](https://arxiv.org/pdf/2302.11774)
- **Fair comparison:** methods that rely on auxiliary data such as events are hard to use when the target city lacks it, which argues for univariate traffic-only protocols — [arXiv 2308.09727](https://arxiv.org/pdf/2308.09727)
- **OpenCity (ACM TIST 2025):** Transformer + GNN foundation model whose zero-shot performance is comparable to full-shot baselines despite distribution shift. Code is on GitHub (HKUDS/OpenCity) and Plus, Base and Mini checkpoints are on Hugging Face — [arXiv 2408.10269](https://arxiv.org/html/2408.10269v1); [GitHub](https://github.com/HKUDS/OpenCity)
- **TopoST (arXiv 2611.15440):** reuses the OpenCity benchmark protocol (pretrain on 20 source datasets, zero-shot on 6 targets in cross-region and cross-city settings) and reports OpenCity and UrbanFM zero-shot numbers — [arXiv 2611.15440](https://arxiv.org/pdf/2611.15440)

### Inferences
- **Proposed evaluation tracks for the Indian benchmark:**
  - (1) full-shot, training every baseline on the Indian dataset;
  - (2) few-shot, training on the target with 1 day, 3 days or 10% of data, plus pretraining on PEMS or LargeST;
  - (3) zero-shot with OpenCity checkpoints, which the repo already uses for PEMS07M;
  - (4) PEMS07M as the reference source domain.
- Report the same metrics and horizons as OpenCity and PEMS07M (MAE/RMSE/MAPE at 15, 30 and 60 minutes) so results line up with the existing PEMS07M runs in this repo.
- Because Indian targets may be at 15-minute or hourly resolution, or ordinal congestion levels, the benchmark loader should declare per-dataset interval and units. Zero-shot foundation-model evaluation should state clearly when the target's sampling interval differs from pretraining, which is 5 minutes for most OpenCity sources.

### Gaps
- I did not confirm whether any cross-city or foundation-model paper has evaluated on an Indian city; none surfaced.
- I did not verify LargeST's role in OpenCity's pretraining corpus here; the search results did not mention it.
