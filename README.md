<h1 align="center">AirQualityBench</h1>

<p align="center"><strong>Global air quality forecasting</strong><br>3,720 monitoring stations · 6 pollutants · 2021–2025</p>

<p align="center"><a href="https://star-learning.github.io/AirQualityBench/?lang=en"><strong>Project website</strong></a></p>

Air quality stations measure different pollutants and often report at different times. In the five-year OpenAQ record used here, just **25.34%** of all possible station–hour–pollutant readings are available. Models use the preceding 24 hours to forecast PM₂.₅, PM₁₀, NO₂, O₃, SO₂ and CO. Only recorded targets contribute to the evaluation.

![Locations of 3,720 monitoring stations and the share of station-hours with a valid reading for each pollutant, 2021–2025.](assets/intro.png)

## News

- **December 4, 2026** · Aligned all **22 benchmark models** under a unified 50-epoch, daily sliding-stride (`step=24`) protocol on the 2025 full test set (8,713 hourly origins and 1,549,788,731 valid targets at 24 h), refreshing the website leaderboard and forecast replays.
- **November 30, 2026** · Added results for **10 new baselines**, bringing the benchmark to **22 models**. BigST, HimNet, MSTHG, PatchSTG, RPMixer, SOFTS, STBP, STDN, STPGNN and STSGNN now have scores at 6, 12, 18 and 24 hours. Their hourly predictions can also be compared on the project website.
- **May 26, 2026** · Added a Hugging Face download for the processed dataset.
- **April 30, 2026** · Released the original benchmark code on GitHub.

<!-- Regenerate the table from the website data with: python scripts/sync_readme_leaderboard.py -->
<!-- COMBINED-LEADERBOARD:START -->

## Leaderboard

**2025 test set · Macro NMAE (lower is better)**

Each column scores forecast hours 1 through the stated horizon. Superscripts show the rank within each column. Rows are ordered by the 24 h result.

| Model | 6 h | 12 h | 18 h | 24 h |
|:---|---:|---:|---:|---:|
| PDFormer | 0.19980 <sup>7</sup> | 0.20365 <sup>3</sup> | 0.20658 <sup>2</sup> | **0.20904** <sup>1</sup> |
| D2STGNN | **0.15732** <sup>1</sup> | **0.18908** <sup>1</sup> | **0.18532** <sup>1</sup> | 0.20911 <sup>2</sup> |
| STTN | 0.18951 <sup>2</sup> | 0.20243 <sup>2</sup> | 0.20711 <sup>3</sup> | 0.20951 <sup>3</sup> |
| STPGNN | 0.19211 <sup>3</sup> | 0.20505 <sup>4</sup> | 0.21085 <sup>4</sup> | 0.21350 <sup>4</sup> |
| STBP | 0.19763 <sup>5</sup> | 0.21085 <sup>6</sup> | 0.21532 <sup>6</sup> | 0.21815 <sup>5</sup> |
| SOFTS | 0.19298 <sup>4</sup> | 0.20787 <sup>5</sup> | 0.21466 <sup>5</sup> | 0.21915 <sup>6</sup> |
| STSGNN | 0.20160 <sup>8</sup> | 0.21911 <sup>10</sup> | 0.22229 <sup>9</sup> | 0.22223 <sup>7</sup> |
| MAGE | 0.19946 <sup>6</sup> | 0.21404 <sup>7</sup> | 0.22011 <sup>7</sup> | 0.22225 <sup>8</sup> |
| Graph WaveNet | 0.20337 <sup>9</sup> | 0.21825 <sup>9</sup> | 0.22222 <sup>8</sup> | 0.22358 <sup>9</sup> |
| RPMixer | 0.20573 <sup>10</sup> | 0.21799 <sup>8</sup> | 0.22393 <sup>10</sup> | 0.22572 <sup>10</sup> |
| DCRNN | 0.20870 <sup>11</sup> | 0.22027 <sup>11</sup> | 0.22448 <sup>11</sup> | 0.22629 <sup>11</sup> |
| STDN | 0.22191 <sup>14</sup> | 0.22743 <sup>12</sup> | 0.22870 <sup>12</sup> | 0.22928 <sup>12</sup> |
| STGCN | 0.22436 <sup>15</sup> | 0.23141 <sup>14</sup> | 0.23409 <sup>13</sup> | 0.23463 <sup>13</sup> |
| AGCRN | 0.21785 <sup>12</sup> | 0.23078 <sup>13</sup> | 0.23541 <sup>14</sup> | 0.23525 <sup>14</sup> |
| PatchSTG | 0.22000 <sup>13</sup> | 0.23259 <sup>15</sup> | 0.23752 <sup>15</sup> | 0.23782 <sup>15</sup> |
| BigST | 0.22662 <sup>16</sup> | 0.23915 <sup>17</sup> | 0.24178 <sup>17</sup> | 0.24255 <sup>16</sup> |
| BiST | 0.22815 <sup>17</sup> | 0.23728 <sup>16</sup> | 0.24101 <sup>16</sup> | 0.24338 <sup>17</sup> |
| DSTAGNN | 0.26366 <sup>18</sup> | 0.27048 <sup>18</sup> | 0.27733 <sup>18</sup> | 0.27662 <sup>18</sup> |
| ASTGCN | 0.29480 <sup>19</sup> | 0.29837 <sup>19</sup> | 0.29995 <sup>19</sup> | 0.30088 <sup>19</sup> |
| HimNet | 0.39574 <sup>21</sup> | 0.37750 <sup>21</sup> | 0.36950 <sup>21</sup> | 0.36312 <sup>20</sup> |
| MSTHG | 0.34498 <sup>20</sup> | 0.34992 <sup>20</sup> | 0.35742 <sup>20</sup> | 0.36383 <sup>21</sup> |
| IGSTGNN | 0.50242 <sup>22</sup> | 0.50418 <sup>22</sup> | 0.50346 <sup>22</sup> | 0.50392 <sup>22</sup> |

Macro NMAE gives each pollutant equal weight. For each pollutant, its MAE is divided by its published standard deviation plus `1e-5` before the six values are averaged. All published 24 h scores use the same 8,713 hourly forecast origins. At shorter horizons, the number of origins varies by model.

<!-- COMBINED-LEADERBOARD:END -->

## Dataset

Download the **[processed benchmark on Hugging Face](https://huggingface.co/datasets/xuxing123/AirQualityBench)** and place the files in `./data/`. The release contains hourly [OpenAQ](https://openaq.org/) observations, the masks that identify valid readings, station metadata and the spatial graph.

| Split | Calendar years | Hourly time steps |
|:---|:---|---:|
| Training | 2021–2023 | 26,280 |
| Validation | 2024 | 8,784 |
| Test | 2025 | 8,760 |

<details>
<summary>File layout and pollutant order</summary>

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

Each yearly HDF5 file contains `values` (float32) and `masks` (boolean), both shaped `(hours, 3720, 6)`. The `station_ids` array gives the station order. The `params` array lists the channels in the order `pm25`, `pm10`, `no2`, `o3`, `so2`, `co`.

Station coordinates are in `selected_nodes_metadata.csv`. The spatial graph uses haversine distance to find each station’s ten nearest neighbors and applies Gaussian weights to the edges.

</details>

<details>
<summary>Normalization statistics</summary>

The released `scaler.csv` provides a mean and standard deviation for each pollutant. The table rounds the values to two decimal places. Observations retain the numerical scales of the source records, whose units can vary within a pollutant.

| Pollutant | Mean | Standard deviation |
|:---|---:|---:|
| PM₂.₅ | 11.66 | 20.87 |
| PM₁₀ | 22.08 | 26.47 |
| NO₂ | 13.26 | 16.06 |
| O₃ | 22.48 | 31.81 |
| SO₂ | 4.08 | 8.72 |
| CO | 228.46 | 416.08 |

</details>

<details>
<summary>Mirror and raw hourly archive</summary>

| Download | Years | Contents | Extraction code |
|:---|:---|:---|:---|
| [Processed dataset mirror](https://pan.baidu.com/s/1EXLj3Mwe_kPdYzGN7M1z3Q?pwd=m457) | 2021–2025 | Yearly HDF5 files, graph and normalization statistics | `m457` |
| [Raw hourly archive](https://pan.baidu.com/s/1gK7K4KbXzwW2EuaHAD1Q8w?pwd=yqda) | 2017–2025 | Daily archives of station-level CSV files | `yqda` |

</details>

## Quick start

With the processed data in `./data/`, run the following from the repository root to train STGCN on 24 hours of history and forecast the next 24 hours.

```bash
python -m pip install torch numpy pandas h5py tqdm
python main.py --model stgcn --w_in 24 --w_out 24 --step 24 --batch_size 16 --epochs 50
```

The [reference trainer](main.py) supports 12 baseline architectures. It writes per-epoch metrics to `results.csv` and saves the weights with the lowest validation `Global_MAE` in the run directory under `outputs/`.

<details>
<summary>Available models and example runs</summary>

Choose a model with `--model`. The available identifiers are `stgcn`, `dcrnn`, `gwn` (Graph WaveNet), `agcrn`, `astgcn`, `sttn`, `pdformer`, `dstagnn`, `d2stgnn`, `mage`, `bist` and `igstgnn`. Each [model](models/) takes inputs and returns predictions shaped `(batch, hours, stations, pollutants)`.

The [runner directory](runner/) contains 48 shell scripts covering the 12 models at four output lengths. For example, this script trains Graph WaveNet for a 24-hour forecast.

```bash
bash runner/run_gwn_24_24.sh
```

</details>

<details>
<summary>Command-line reference</summary>

| Option | Default | Purpose |
|:---|:---|:---|
| `--model` | `stgcn` | Baseline architecture |
| `--data_dir` | `./data` | Directory containing yearly HDF5 files |
| `--adj_path` | `./data/adj_mx_10.pkl` | Station graph |
| `--scaler_path` | `./data/scaler.csv` | Pollutant normalization statistics |
| `--w_in` / `--w_out` | `24` / `24` | Hours of history and hours to forecast |
| `--step` | `1` | Hours between consecutive window starts in each split |
| `--batch_size` / `--epochs` | `64` / `100` | Windows per batch and training epochs |
| `--lr` / `--weight_decay` | `0.001` / `1e-5` | Adam learning rate and weight decay |
| `--gpu` | `0` | CUDA device index when CUDA is available |
| `--output_dir` | `./outputs` | Parent directory for training runs |
| `--resume_dir` | Empty | Existing run directory containing saved weights and logs |

</details>

<details>
<summary>Training and evaluation in the reference trainer</summary>

Training minimizes masked MAE on standardized values with Adam. The learning-rate scheduler monitors validation `Global_MAE` with a patience of five epochs and a reduction factor of 0.5.

At each epoch the trainer computes MAE, MSE, RMSE and MAPE on the validation and test splits after inverse normalization. Each batch produces one set of metrics across all valid observations and one set per pollutant. The CSV records the mean of the batch metrics. MAPE uses `abs(target) + 0.1` in its denominator.

To continue a run, pass its directory through `--resume_dir`. The trainer loads the saved best weights and continues from the epoch following that checkpoint with a fresh optimizer and scheduler.

</details>

## License

MIT
