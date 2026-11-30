# AirQualityBench

AirQualityBench evaluates hourly forecasts for six air pollutants at **3,720 OpenAQ monitoring stations**. The 2021–2025 release preserves gaps in the station records. Across all stations, hours and pollutants, **25.34%** of readings are available.

**[Project website](https://star-learning.github.io/AirQualityBench/?lang=en)**

![Locations of 3,720 monitoring stations and the percentage of station-hours with a valid reading for each of six pollutants, 2021–2025.](assets/intro.png)

<!-- Regenerate the table from the website data with: python scripts/sync_readme_leaderboard.py -->
<!-- COMBINED-LEADERBOARD:START -->

## Leaderboard

Scores cover forecast hours 1 through each horizon on the 2025 test set. Macro NMAE is the unweighted mean of `MAE / (published standard deviation + 1e-5)` across pollutants. Lower is better. Superscripts give the rank within each column. Rows follow the 24 h ranking.

| Model | 6 h | 12 h | 18 h | 24 h |
|:---|---:|---:|---:|---:|
| Graph WaveNet | 0.16054 <sup>4</sup> | 0.19394 <sup>3</sup> | 0.19386 <sup>3</sup> | **0.18130** <sup>1</sup> |
| DCRNN | **0.15723** <sup>1</sup> | 0.19720 <sup>4</sup> | 0.19775 <sup>4</sup> | 0.19415 <sup>2</sup> |
| STGCN | 0.17685 <sup>6</sup> | 0.20838 <sup>9</sup> | 0.20088 <sup>6</sup> | 0.20406 <sup>3</sup> |
| D2STGNN | 0.15732 <sup>2</sup> | 0.18908 <sup>2</sup> | 0.18532 <sup>2</sup> | 0.20911 <sup>4</sup> |
| PDFormer | 0.18772 <sup>7</sup> | 0.19753 <sup>5</sup> | 0.20751 <sup>7</sup> | 0.20942 <sup>5</sup> |
| STTN | 0.15817 <sup>3</sup> | **0.18472** <sup>1</sup> | **0.18196** <sup>1</sup> | 0.21053 <sup>6</sup> |
| STPGNN | 0.19211 <sup>8</sup> | 0.20505 <sup>7</sup> | 0.21085 <sup>8</sup> | 0.21350 <sup>7</sup> |
| STBP | 0.19763 <sup>10</sup> | 0.21085 <sup>10</sup> | 0.21532 <sup>10</sup> | 0.21815 <sup>8</sup> |
| SOFTS | 0.19298 <sup>9</sup> | 0.20787 <sup>8</sup> | 0.21466 <sup>9</sup> | 0.21915 <sup>9</sup> |
| MAGE | 0.16666 <sup>5</sup> | 0.19998 <sup>6</sup> | 0.19894 <sup>5</sup> | 0.22194 <sup>10</sup> |
| STSGNN | 0.20160 <sup>11</sup> | 0.21911 <sup>12</sup> | 0.22229 <sup>11</sup> | 0.22223 <sup>11</sup> |
| RPMixer | 0.20573 <sup>13</sup> | 0.21799 <sup>11</sup> | 0.22393 <sup>12</sup> | 0.22572 <sup>12</sup> |
| STDN | 0.22191 <sup>16</sup> | 0.22743 <sup>13</sup> | 0.22870 <sup>13</sup> | 0.22928 <sup>13</sup> |
| AGCRN (corrected) | 0.21785 <sup>14</sup> | 0.23078 <sup>14</sup> | 0.23541 <sup>14</sup> | 0.23525 <sup>14</sup> |
| PatchSTG | 0.22000 <sup>15</sup> | 0.23259 <sup>15</sup> | 0.23752 <sup>15</sup> | 0.23782 <sup>15</sup> |
| BigST | 0.22662 <sup>17</sup> | 0.23915 <sup>17</sup> | 0.24178 <sup>16</sup> | 0.24255 <sup>16</sup> |
| DSTAGNN | 0.20479 <sup>12</sup> | 0.23367 <sup>16</sup> | 0.25322 <sup>17</sup> | 0.27296 <sup>17</sup> |
| ASTGCN | 0.28424 <sup>19</sup> | 0.33537 <sup>18</sup> | 0.30137 <sup>18</sup> | 0.30121 <sup>18</sup> |
| HimNet | 0.39574 <sup>21</sup> | 0.37750 <sup>20</sup> | 0.36950 <sup>20</sup> | 0.36312 <sup>19</sup> |
| MSTHG | 0.34498 <sup>20</sup> | 0.34992 <sup>19</sup> | 0.35742 <sup>19</sup> | 0.36383 <sup>20</sup> |
| BiST | 0.27373 <sup>18</sup> | 0.38968 <sup>21</sup> | 0.41865 <sup>21</sup> | 0.42287 <sup>21</sup> |
| IGSTGNN | 0.42341 <sup>22</sup> | 0.50359 <sup>22</sup> | 0.50235 <sup>22</sup> | 0.50393 <sup>22</sup> |

All published 24 h scores use the same 8,713 hourly forecast origins. At shorter horizons, the number of origins varies by model.

<!-- COMBINED-LEADERBOARD:END -->

## Dataset

The processed benchmark and its station metadata are available on [Hugging Face](https://huggingface.co/datasets/xuxing123/AirQualityBench). The observations come from [OpenAQ](https://openaq.org/).

| Download | Period | Contents |
|:---|:---|:---|
| [Processed dataset mirror](https://pan.baidu.com/s/1EXLj3Mwe_kPdYzGN7M1z3Q?pwd=m457) | 2021–2025 | Yearly HDF5 files, station graph and normalization statistics. Extraction code `m457`. |
| [Raw hourly archive](https://pan.baidu.com/s/1gK7K4KbXzwW2EuaHAD1Q8w?pwd=yqda) | 2017–2025 | Daily archives of hourly CSV readings by station. Extraction code `yqda`. |

| Split | Years | Hourly slots |
|:---|:---|---:|
| Training | 2021–2023 | 26,280 |
| Validation | 2024 | 8,784 |
| Test | 2025 | 8,760 |

<details>
<summary>Dataset files and normalization statistics</summary>

Extract the processed files into `./data/`.

```text
data/
├── aq_compact_2021.h5
├── aq_compact_2022.h5
├── aq_compact_2023.h5
├── aq_compact_2024.h5
├── aq_compact_2025.h5
├── adj_mx_10.pkl
├── scaler.csv
└── selected_nodes_metadata.csv
```

Each yearly HDF5 file stores `values` (float32) and `masks` (boolean) with shape `(hours, 3720, 6)`. The `station_ids` and `params` arrays give the station and pollutant order. Station coordinates are in `selected_nodes_metadata.csv`. The graph connects each station to its ten nearest neighbors by haversine distance and assigns Gaussian distance weights.

The released `scaler.csv` contains the following per-pollutant normalization statistics.

| Pollutant | Mean | Standard deviation |
|:---|---:|---:|
| PM₂.₅ | 11.66 | 20.87 |
| PM₁₀ | 22.08 | 26.47 |
| NO₂ | 13.26 | 16.06 |
| O₃ | 22.48 | 31.81 |
| SO₂ | 4.08 | 8.72 |
| CO | 228.46 | 416.08 |

</details>

## Models

The leaderboard compares 22 models. The 12 baselines available through `main.py` are STGCN, DCRNN, Graph WaveNet, AGCRN, ASTGCN, STTN, PDFormer, DSTAGNN, D2STGNN, MAGE, BiST and IGSTGNN. Their inputs and outputs have shape `(batch, hours, stations, pollutants)`.

## Installation

```bash
pip install torch numpy pandas h5py tqdm
```

## Quick Start

```bash
# Train STGCN with 24h input, 12h prediction
python main.py --model stgcn --w_in 24 --w_out 12 --step 12 --batch_size 32 --epochs 50 --gpu 0
```

<details>
<summary>Command-line arguments</summary>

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

</details>

### Batch runner scripts

The `runner/` directory contains 48 scripts for the 12 baseline models and four horizons.
```bash
bash runner/run_stgcn_24_12.sh
bash runner/run_gwn_24_24.sh
bash runner/run_pdformer_24_6.sh
```

## Metrics

After inverse normalization, the baseline evaluator computes errors on the released numerical scale of each pollutant. Source units can vary within a pollutant. Only observations flagged as valid contribute to the errors below.

- **MAE**: `Σ|pred - label| · mask / Σ mask`
- **MSE**: `Σ(pred - label)² · mask / Σ mask`
- **RMSE**: `√MSE`
- **MAPE**: `Σ(|pred - label| / (|label| + ε)) · mask / Σ mask`

The baseline evaluator reports each metric separately for each pollutant and pooled over all valid observations. Its MAPE denominator uses `|label| + 0.1`.

## Baseline training

- **Optimizer**: Adam with ReduceLROnPlateau scheduler (patience=5, factor=0.5)
- **Training objective**: Masked MAE on normalized values
- **Checkpointing**: Best model selected by validation Global_MAE
- **Resume**: Auto-detects existing checkpoints via `--resume_dir`
- **Logging**: Per-epoch CSV with all global and per-pollutant metrics


<details>
<summary>Release history</summary>

- May 2026 · Dataset released on Hugging Face.
- April 2026 · Initial GitHub release.

</details>

## License

MIT
