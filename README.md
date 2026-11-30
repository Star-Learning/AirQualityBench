# AirQualityBench

A global-scale air quality forecasting benchmark for spatio-temporal graph neural networks, featuring **3,720 monitoring stations** across the world with **authentic missing patterns** and **physical-scale evaluation**.

## Interactive benchmark site

[English website](https://star-learning.github.io/AirQualityBench/?lang=en) · [中文网站](https://star-learning.github.io/AirQualityBench/?lang=zh)

The website shows the station network, forecast replay, leaderboard, and dataset coverage. Each replay follows one station and forecast origin from the 2025 test split. Use **Select models** to compare any combination of the 22 leaderboard models across six synchronized pollutant charts. Graph WaveNet, DCRNN, and STGCN are selected on the first visit. The browser remembers later selections, including an observations-only view. The visible replay loops by default and starts paused when the browser requests reduced motion. Use the shared timeline to inspect the same hour across all six charts.

## Overview

AirQualityBench preserves differences in station coverage, pollutant-specific missingness and irregular gaps in hourly observations. The dataset spans **5 years (2021–2025)** and **6 pollutants**. The leaderboard compares **22 forecasting models** at **6h, 12h, 18h and 24h**.

![intro](assets/intro.png)

### Key Features

- **Global scale**: 3,720 active stations selected from ~19,500 OpenAQ stations, spanning 7 continents
- **Authentic missingness**: No synthetic imputation; evaluation uses boolean masks to only score valid observations
- **Masked evaluation**: errors are computed on released concentration values after inverse normalization, using valid targets.
- **Multi-pollutant**: 6 pollutants — PM2.5, PM10, NO2, O3, SO2, CO
- **Model coverage**: 12 original baselines and 10 additional forecasting models evaluated on the same station network

<!-- COMBINED-LEADERBOARD:START -->

## Leaderboard

Each table ranks the models on the 2025 test set by Macro NMAE (lower is better). The score averages the six pollutant MAEs after dividing each by its training standard deviation plus `1e-5`. Each score covers all forecast leads from hour 1 through the selected horizon. Test origins count hourly forecast starts, and valid labels count the station–pollutant observations scored across all leads.

The ten additional models use benchmark-specific adaptations. All models use the same test origins at 24h. The shorter horizons cover different numbers of origins, shown alongside each score.

<details open>
<summary>6-hour forecast</summary>

| Rank | Model | Macro NMAE ↓ | Macro NRMSE ↓ | Test origins | Valid labels |
|---:|---|---:|---:|---:|---:|
| 1 | DCRNN | 0.15723 | 0.55570 | 8,731 | 388,247,642 |
| 2 | D2STGNN | 0.15732 | 0.52422 | 8,731 | 388,247,642 |
| 3 | STTN | 0.15817 | 0.51574 | 8,731 | 388,247,642 |
| 4 | Graph WaveNet | 0.16054 | 0.53718 | 8,731 | 388,247,642 |
| 5 | MAGE | 0.16666 | 0.51395 | 8,731 | 388,247,642 |
| 6 | STGCN | 0.17685 | 0.53688 | 8,731 | 388,247,642 |
| 7 | PDFormer | 0.18772 | 0.59648 | 8,731 | 388,247,642 |
| 8 | STPGNN | 0.19211 | 0.56113 | 8,713 | 387,432,870 |
| 9 | SOFTS | 0.19298 | 0.62221 | 8,713 | 387,432,870 |
| 10 | STBP | 0.19763 | 0.57002 | 8,713 | 387,432,870 |
| 11 | STSGNN | 0.20160 | 0.61293 | 8,713 | 387,432,870 |
| 12 | DSTAGNN | 0.20479 | 0.60442 | 8,731 | 388,247,642 |
| 13 | RPMixer | 0.20573 | 0.56972 | 8,713 | 387,432,870 |
| 14 | AGCRN (corrected) | 0.21785 | 0.65337 | 8,731 | 388,247,642 |
| 15 | PatchSTG | 0.22000 | 0.57465 | 8,713 | 387,432,870 |
| 16 | STDN | 0.22191 | 0.65000 | 8,713 | 387,432,870 |
| 17 | BigST | 0.22662 | 0.58478 | 8,713 | 387,432,870 |
| 18 | BiST | 0.27373 | 0.71606 | 8,731 | 388,247,642 |
| 19 | ASTGCN | 0.28424 | 0.73623 | 8,731 | 388,247,642 |
| 20 | MSTHG | 0.34498 | 0.79989 | 8,713 | 387,432,870 |
| 21 | HimNet | 0.39574 | 0.76726 | 8,713 | 387,432,870 |
| 22 | IGSTGNN | 0.42341 | 0.93023 | 8,731 | 388,247,642 |

</details>

<details>
<summary>12-hour forecast</summary>

| Rank | Model | Macro NMAE ↓ | Macro NRMSE ↓ | Test origins | Valid labels |
|---:|---|---:|---:|---:|---:|
| 1 | STTN | 0.18472 | 0.56286 | 8,725 | 775,971,280 |
| 2 | D2STGNN | 0.18908 | 0.58232 | 8,725 | 775,971,280 |
| 3 | Graph WaveNet | 0.19394 | 0.59569 | 8,725 | 775,971,280 |
| 4 | DCRNN | 0.19720 | 0.62368 | 8,725 | 775,971,280 |
| 5 | PDFormer | 0.19753 | 0.61484 | 8,725 | 775,971,280 |
| 6 | MAGE | 0.19998 | 0.57110 | 8,725 | 775,971,280 |
| 7 | STPGNN | 0.20505 | 0.58558 | 8,713 | 774,882,931 |
| 8 | SOFTS | 0.20787 | 0.63611 | 8,713 | 774,882,931 |
| 9 | STGCN | 0.20838 | 0.59496 | 8,725 | 775,971,280 |
| 10 | STBP | 0.21085 | 0.59418 | 8,713 | 774,882,931 |
| 11 | RPMixer | 0.21799 | 0.59495 | 8,713 | 774,882,931 |
| 12 | STSGNN | 0.21911 | 0.64187 | 8,713 | 774,882,931 |
| 13 | STDN | 0.22743 | 0.65807 | 8,713 | 774,882,931 |
| 14 | AGCRN (corrected) | 0.23078 | 0.67539 | 8,725 | 775,971,280 |
| 15 | PatchSTG | 0.23259 | 0.60043 | 8,713 | 774,882,931 |
| 16 | DSTAGNN | 0.23367 | 0.66119 | 8,725 | 775,971,280 |
| 17 | BigST | 0.23915 | 0.60872 | 8,713 | 774,882,931 |
| 18 | ASTGCN | 0.33537 | 0.78361 | 8,725 | 775,971,280 |
| 19 | MSTHG | 0.34992 | 0.80235 | 8,713 | 774,882,931 |
| 20 | HimNet | 0.37750 | 0.76397 | 8,713 | 774,882,931 |
| 21 | BiST | 0.38968 | 0.86559 | 8,725 | 775,971,280 |
| 22 | IGSTGNN | 0.50359 | 1.00684 | 8,725 | 775,971,280 |

</details>

<details>
<summary>18-hour forecast</summary>

| Rank | Model | Macro NMAE ↓ | Macro NRMSE ↓ | Test origins | Valid labels |
|---:|---|---:|---:|---:|---:|
| 1 | STTN | 0.18196 | 0.56195 | 8,719 | 1,163,152,821 |
| 2 | D2STGNN | 0.18532 | 0.58465 | 8,719 | 1,163,152,821 |
| 3 | Graph WaveNet | 0.19386 | 0.59481 | 8,719 | 1,163,152,821 |
| 4 | DCRNN | 0.19775 | 0.62503 | 8,719 | 1,163,152,821 |
| 5 | MAGE | 0.19894 | 0.57268 | 8,719 | 1,163,152,821 |
| 6 | STGCN | 0.20088 | 0.57442 | 8,719 | 1,163,152,821 |
| 7 | PDFormer | 0.20751 | 0.63441 | 8,719 | 1,163,152,821 |
| 8 | STPGNN | 0.21085 | 0.59751 | 8,713 | 1,162,338,049 |
| 9 | SOFTS | 0.21466 | 0.64235 | 8,713 | 1,162,338,049 |
| 10 | STBP | 0.21532 | 0.60199 | 8,713 | 1,162,338,049 |
| 11 | STSGNN | 0.22229 | 0.64559 | 8,713 | 1,162,338,049 |
| 12 | RPMixer | 0.22393 | 0.60843 | 8,713 | 1,162,338,049 |
| 13 | STDN | 0.22870 | 0.65866 | 8,713 | 1,162,338,049 |
| 14 | AGCRN (corrected) | 0.23541 | 0.68098 | 8,719 | 1,163,152,821 |
| 15 | PatchSTG | 0.23752 | 0.61190 | 8,713 | 1,162,338,049 |
| 16 | BigST | 0.24178 | 0.61468 | 8,713 | 1,162,338,049 |
| 17 | DSTAGNN | 0.25322 | 0.69302 | 8,719 | 1,163,152,821 |
| 18 | ASTGCN | 0.30137 | 0.76500 | 8,719 | 1,163,152,821 |
| 19 | MSTHG | 0.35742 | 0.81604 | 8,713 | 1,162,338,049 |
| 20 | HimNet | 0.36950 | 0.76199 | 8,713 | 1,162,338,049 |
| 21 | BiST | 0.41865 | 0.89353 | 8,719 | 1,163,152,821 |
| 22 | IGSTGNN | 0.50235 | 1.00669 | 8,719 | 1,163,152,821 |

</details>

<details>
<summary>24-hour forecast</summary>

| Rank | Model | Macro NMAE ↓ | Macro NRMSE ↓ | Test origins | Valid labels |
|---:|---|---:|---:|---:|---:|
| 1 | Graph WaveNet | 0.18130 | 0.58020 | 8,713 | 1,549,788,731 |
| 2 | DCRNN | 0.19415 | 0.61693 | 8,713 | 1,549,788,731 |
| 3 | STGCN | 0.20406 | 0.58454 | 8,713 | 1,549,788,731 |
| 4 | D2STGNN | 0.20911 | 0.62193 | 8,713 | 1,549,788,731 |
| 5 | PDFormer | 0.20942 | 0.62842 | 8,713 | 1,549,788,731 |
| 6 | STTN | 0.21053 | 0.60535 | 8,713 | 1,549,788,731 |
| 7 | STPGNN | 0.21350 | 0.60294 | 8,713 | 1,549,788,731 |
| 8 | STBP | 0.21815 | 0.60807 | 8,713 | 1,549,788,731 |
| 9 | SOFTS | 0.21915 | 0.64681 | 8,713 | 1,549,788,731 |
| 10 | MAGE | 0.22194 | 0.61144 | 8,713 | 1,549,788,731 |
| 11 | STSGNN | 0.22223 | 0.64302 | 8,713 | 1,549,788,731 |
| 12 | RPMixer | 0.22572 | 0.61237 | 8,713 | 1,549,788,731 |
| 13 | STDN | 0.22928 | 0.65723 | 8,713 | 1,549,788,731 |
| 14 | AGCRN (corrected) | 0.23525 | 0.67826 | 8,713 | 1,549,788,731 |
| 15 | PatchSTG | 0.23782 | 0.61435 | 8,713 | 1,549,788,731 |
| 16 | BigST | 0.24255 | 0.61792 | 8,713 | 1,549,788,731 |
| 17 | DSTAGNN | 0.27296 | 0.71212 | 8,713 | 1,549,788,731 |
| 18 | ASTGCN | 0.30121 | 0.76119 | 8,713 | 1,549,788,731 |
| 19 | HimNet | 0.36312 | 0.75736 | 8,713 | 1,549,788,731 |
| 20 | MSTHG | 0.36383 | 0.82438 | 8,713 | 1,549,788,731 |
| 21 | BiST | 0.42287 | 0.90418 | 8,713 | 1,549,788,731 |
| 22 | IGSTGNN | 0.50393 | 1.00638 | 8,713 | 1,549,788,731 |

</details>

<!-- COMBINED-LEADERBOARD:END -->

## News

- **2026.05** — The AirQualityBench dataset is now available on Hugging Face: [huggingface.co/datasets/xuxing123/AirQualityBench](https://huggingface.co/datasets/xuxing123/AirQualityBench)
- **2026.04** — Initial release of AirQualityBench on GitHub.

## Dataset

### Download

**Raw hourly data** (2017–2025, .csv): Daily tar.gz archives containing hourly CSV readings per station from OpenAQ. Download: [openaq_tar_gz](https://pan.baidu.com/s/1gK7K4KbXzwW2EuaHAD1Q8w?pwd=yqda) (extraction code: `yqda`)

**Processed dataset** (2021–2025, .h5): [aq_data.zip](https://pan.baidu.com/s/1EXLj3Mwe_kPdYzGN7M1z3Q?pwd=m457) (extraction code: `m457`)

The dataset is derived from the [OpenAQ](https://openaq.org/) platform. 

After downloading and extracting, place the files under `./data/`:
```
data/
├── aq_compact_2021.h5
├── aq_compact_2022.h5
├── aq_compact_2023.h5
├── aq_compact_2024.h5
├── aq_compact_2025.h5
├── adj_mx_10.pkl
├── scaler.csv
├── selected_nodes_metadata.csv
```

After station filtering, 3,720 stations were retained. Raw hourly values are stored in yearly HDF5 files with associated boolean masks encoding valid observations.

| Pollutant | Mean | Std |
|-----------|------|-----|
| PM2.5 | 11.66 | 20.87 |
| PM10 | 22.08 | 26.47 |
| NO2 | 13.26 | 16.06 |
| O3 | 22.48 | 31.81 |
| SO2 | 4.08 | 8.72 |
| CO | 228.46 | 416.08 |

### Data Split

| Split | Years | Approx. Hours |
|-------|-------|---------------|
| Train | 2021–2023 | ~26,280 |
| Validation | 2024 | ~8,784 |
| Test | 2025 | ~8,760 |

### Data Format

Each yearly HDF5 file (`aq_compact_{year}.h5`) contains:
- `data`: float32 array of shape `(T, 3720, 6)` — hourly pollutant concentrations
- `mask`: bool array of shape `(T, 3720, 6)` — valid observation flags
- `coords`: station metadata array

The spatial adjacency matrix `adj_mx_10.pkl` is constructed via KNN (k=10) with Haversine distance and Gaussian kernel weighting.



## Models

All models follow a unified interface: input `(B, T_in, N, C)` → output `(B, T_out, N, C)` where N = 3,720 nodes, C = 6 pollutants. The model zoo includes **STGCN**, **DCRNN**, **Graph WaveNet**, **AGCRN**, **ASTGCN**, **STTN**, **PDFormer**, **DSTAGNN**, **D2STGNN**, **MAGE**, **BiST**, and **IGSTGNN**.

## Installation

```bash
pip install torch numpy pandas h5py tqdm
```

## Quick Start

```bash
# Train STGCN with 24h input, 12h prediction
python main.py --model stgcn --w_in 24 --w_out 12 --step 12 --batch_size 32 --epochs 50 --gpu 0
```

### Command-line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `stgcn` | Model: `stgcn`, `dcrnn`, `gwn`, `agcrn`, `pdformer`, `astgcn`, `sttn`, `dstagnn`, `d2stgnn`, `mage`, `bist`, `igstgnn` |
| `--data_dir` | `./data` | Path to HDF5 files |
| `--scaler_path` | `./data/scaler.csv` | Path to normalization scaler |
| `--adj_path` | `./data/adj_mx_10.pkl` | Path to adjacency matrix |
| `--output_dir` | `./outputs` | Experiment output directory |
| `--w_in` | `24` | Input window size (hours) |
| `--w_out` | `24` | Output window size (hours) |
| `--step` | `1` | Sliding window step |
| `--batch_size` | `64` | Batch size |
| `--lr` | `0.001` | Learning rate |
| `--epochs` | `100` | Number of epochs |
| `--gpu` | `0` | GPU device ID |
| `--weight_decay` | `1e-5` | Weight decay |
| `--resume_dir` | `""` | Checkpoint resume directory |

### Batch Runner Scripts

Ready-to-use shell scripts for all model × horizon combinations are in `runner/`:
```bash
bash runner/run_stgcn_24_12.sh
bash runner/run_gwn_24_24.sh
bash runner/run_pdformer_24_6.sh
# ... 48 scripts total
```

## Metrics

All metrics are computed on **physical-scale (de-normalized) values**, with masks applied to ignore missing observations:

- **MAE**: `Σ|pred - label| · mask / Σ mask`
- **MSE**: `Σ(pred - label)² · mask / Σ mask`
- **RMSE**: `√MSE`
- **MAPE**: `Σ(|pred - label| / (|label| + ε)) · mask / Σ mask`

Metrics are reported both globally (averaged over all stations and pollutants) and per-pollutant.

## Training

- **Optimizer**: Adam with ReduceLROnPlateau scheduler (patience=5, factor=0.5)
- **Training objective**: Masked MAE on normalized values
- **Checkpointing**: Best model selected by validation Global_MAE
- **Resume**: Auto-detects existing checkpoints via `--resume_dir`
- **Logging**: Per-epoch CSV with all global and per-pollutant metrics


## License

MIT
