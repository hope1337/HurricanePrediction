# Typhoon Trajectory Prediction in the Western North Pacific

Data Science course project (Fall 2026, Group 15). We forecast the position of a
typhoon center for the next 48 hours (8 steps of 6 h) from its last 24 hours
(5 observed positions), using NOAA IBTrACS v04r01 and a controlled comparison of
deep learning models:

- **4 architectures:** RNN, GRU, LSTM, Transformer encoder
- **2 forecasting strategies:** Direct (all 8 steps at once) and Recursive (1 step, fed back 8 times)
- **3 input settings:** A = position only, B = position + speed + heading (sin/cos), C = position + east/north velocity
- **= 24 configurations**, all evaluated on the same 2,207 test windows (98 storms, seasons 2021-2024)

Best result: **Direct Transformer + Setting C, ADE 231.57 km, FDE (+48 h) 455.77 km.**

This repository contains the code, the processed data, all 24 trained checkpoints,
the result tables/figures, and an offline web demo.

## Contents

1. [Install the environment](#1-install-the-environment)
2. [Data](#2-data)
3. [How to execute the program](#3-how-to-execute-the-program)
4. [How to reproduce the results](#4-how-to-reproduce-the-results)
5. [Repository structure](#5-repository-structure)
6. [Notes](#6-notes)

---

## 1. Install the environment

**Requirements:** Python 3.11 or newer (`pandas>=3.0` in `requirements.txt` needs it),
Git and enough disk space for PyTorch. A GPU is optional: every script also runs on CPU.
Node.js 18 or newer is needed only for the web demo (Section 3.5).

The commands below work in a terminal on Windows (PowerShell), Linux and macOS.

```bash
# 1. Get the code
git clone https://github.com/hope1337/HurricanePrediction.git
cd HurricanePrediction

# 2. Create and activate an environment (conda shown; python -m venv works too)
conda create -n typhoon python=3.11 -y
conda activate typhoon

# 3. (CPU-only machines, optional) install the small CPU build of PyTorch first.
#    Skip this line if you have a CUDA GPU or do not care about download size.
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 4. Install the remaining dependencies (this also installs torch if it is missing)
pip install -r requirements.txt
```

If `cartopy` fails to build with pip, install it with
`conda install -c conda-forge cartopy` and run step 4 again.

**Check the installation** (all tests should pass):

```bash
python -c "import torch, numpy, pandas; print(torch.__version__, numpy.__version__, pandas.__version__)"
python -m pytest tests/ -q
```

## 2. Data

| Path | Size | Source |
|---|---|---|
| `data/IBTrACS.WP.v04r01.nc` | about 9 MB | Included in the repository. If it is missing, download `IBTrACS.WP.v04r01.nc` from [NOAA IBTrACS v04r01](https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/netcdf/) and place it in `data/`. |
| `data/processed/` | about 17 MB | Included. Regenerated from the `.nc` file by `scripts/preprocess.py` (Section 3.1). |
| `experiments/checkpoints/` | 24 model folders | Included (`best.pt` per model), so evaluation and the demo need no training. |

After preprocessing, the split is 27,719 training windows (1980-2016), 2,499
validation windows (2017-2020) and 2,207 test windows from 98 storms (2021-2024).
These counts are also written to `data/processed/dataset_metadata.json`.

## 3. How to execute the program

Run every command from the repository root. Each script has `--help`.

### 3.1 Preprocess the raw data

```bash
python scripts/preprocess.py --config configs/data.yaml
```

Reads `data/IBTrACS.WP.v04r01.nc` and writes `train.npz`, `validation.npz`,
`test.npz`, `scalers.joblib` and metadata into `data/processed/` (about 1 minute).
Settings (seasons, splits, 6-hour sampling, window length) are in `configs/data.yaml`.

### 3.2 Evaluate a trained model (fastest way to see a result)

```bash
python scripts/evaluate.py \
    --checkpoint experiments/checkpoints/transformer_direct_C_s0/best.pt \
    --split test
```

Expected output: `n=2207 storms=98` and `ADE=231.6 km  FDE=455.8 km`, followed by the
mean track error (MTE) at each lead time. Add `--out result.json` to save the metrics.

Checkpoint folders are named `<architecture>_<strategy>_<feature>_s<seed>`, for example
`lstm_recursive_B_s0`. Architectures: `rnn`, `gru`, `lstm`, `transformer`.
Strategies: `direct`, `recursive`. Features: `A`, `B`, `C`.

To compare two models on exactly the same test windows:

```bash
python scripts/compare_transformer.py \
    --transformer experiments/checkpoints/transformer_direct_A_s0/best.pt \
    --lstm experiments/checkpoints/lstm_direct_A_s0/best.pt
```

### 3.3 Train one model

```bash
python scripts/train.py --model transformer --strategy direct --feature C
```

Options: `--model {rnn,gru,lstm,transformer}`, `--strategy {direct,recursive}`,
`--feature {A,B,C}`, `--seed`, `--epochs`, `--device {cpu,cuda}` and
`--run-tag NAME` (changes the output folder name). Defaults come from
`configs/training.yaml` (hidden size 64, 2 layers, dropout 0.1, Adam with learning
rate 1e-3, batch size 64, Huber loss with delta 50 km, up to 100 epochs with early
stopping after 15 epochs, seed 0). The best checkpoint (lowest validation ADE) is saved to
`experiments/checkpoints/<tag>/best.pt`, together with `history.json` and `summary.json`.

By default this overwrites the bundled checkpoint with the same name. To keep it,
train under a different name and then evaluate that checkpoint:

```bash
python scripts/train.py --model transformer --strategy direct --feature C --run-tag my_run
python scripts/evaluate.py --checkpoint experiments/checkpoints/my_run/best.pt --split test
```

### 3.4 Plot predictions on real storms

```bash
python scripts/visualize_predictions.py --rank worst --top 3
```

Draws the observed history, the true future track and the predictions of the selected
checkpoints, and saves PNG files to `experiments/figures/tracks/`. Use `--storm-id`,
`--index` or `--checkpoint` (repeatable) to choose what to plot.

### 3.5 Run the web demo (offline)

The demo (Vite + React + MapLibre + deck.gl) replays precomputed forecasts of the
seven Setting C models on six 2021-2024 test storms. It needs Node.js 18 or newer.

```bash
cd demo
npm install
npm run dev          # open http://localhost:5173
```

For a static build, run `npm run build` followed by `npm run preview`. The demo reads
`demo/public/data/storms.json`, which is already in the repository. To regenerate it
from the checkpoints, run `python scripts/export_demo_data.py` from the repository root.
More details are in [`demo/README.md`](demo/README.md).

## 4. How to reproduce the results

All results in the report and slides come from the 24 configurations above, with
seed 0, evaluated on the full test split. Steps 1 to 3 below reproduce the numbers;
step 4 reproduces the figures.

**Step 1. Environment and data.** Follow Section 1, then:

```bash
python scripts/preprocess.py --config configs/data.yaml
```

Check that the console and `data/processed/dataset_metadata.json` report
27,719 / 2,499 / 2,207 windows for train / validation / test.

**Step 2. Train and evaluate all 24 models.**

```bash
python scripts/complete_exp.py
```

For each of the 24 configurations this script trains the model if
`experiments/checkpoints/<tag>/best.pt` does not exist, evaluates it on the test split,
checks that it saw 2,207 windows and 98 storms, and writes
`experiments/results/full_comparison.csv` (MTE at +6/12/24/48 h, ADE, FDE, parameter count).
Because the checkpoints are included, a first run only evaluates them.

To retrain everything from scratch, first move the old checkpoints away, then run the script again:

```bash
mv experiments/checkpoints experiments/checkpoints_original      # Windows: move
python scripts/complete_exp.py
```

Training time depends on the machine: in our runs the RNN, GRU and LSTM models took
about 1.5 to 5 minutes each (see `train_time_s` in `experiments/results/main_comparison.csv`).
We ran 8 of the 24 models on CPU and 16 on an RTX 3080 GPU.

**Step 3. Compare with the reported numbers.** Test ADE and FDE in km:

| Configuration | ADE | FDE (+48 h) |
|---|---:|---:|
| Direct Transformer, Setting C (best) | 231.57 | 455.77 |
| Direct Transformer, Setting A | 234.03 | 459.54 |
| Direct LSTM, Setting A (baseline) | 244.11 | 472.79 |
| Recursive Transformer, Setting A (worst FDE) | 256.86 | 525.55 |

Across the 24 runs, ADE ranges from 231.57 to 265.13 km and FDE from 455.77 to 525.55 km.
The full table is in `experiments/figures/final_report/figure_source_metrics.csv`.
Retrained models can differ by a small amount because of hardware and library versions
(training is seeded and uses deterministic algorithms where PyTorch allows it);
the supplied checkpoints reproduce the reported values.

**Step 4. Regenerate the report figures and tables.**

```bash
python scripts/make_report_figures.py
```

This evaluates all 24 checkpoints and writes figures (PNG and PDF) and the source tables to
`experiments/figures/final_report/`: MTE by horizon, Direct vs Recursive gap, feature-ablation
heatmap, movement-regime analysis, validation ADE curves, and the four-case trajectory
comparison (`trajectory_comparison_A_direct.png`, Fig. 7 in the report).
Use `--skip-validation-curves` or `--skip-trajectories` to save time.

**Optional experiments.** These retrain models with the **same names as the bundled
checkpoints and overwrite them**, so back up `experiments/` first.

```bash
python scripts/run_experiments.py --experiment main       # RNN/GRU/LSTM, both strategies, Setting C
python scripts/run_experiments.py --experiment ablation   # LSTM Direct, Settings A/B/C
python scripts/run_experiments.py --experiment movement   # straight vs turning vs slow storms (after "main")
python -m scripts.eda.run_eda --input data/IBTrACS.WP.v04r01.nc --out EDA   # exploratory data analysis
```

They write CSV files to `experiments/results/`, figures to `experiments/figures/`, and
`experiments/report.md`. The EDA command writes figures and tables to `EDA/`.

## 5. Repository structure

```text
HurricanePrediction/
├── README.md
├── requirements.txt
├── configs/                 data.yaml, models.yaml, training.yaml
├── data/
│   ├── IBTrACS.WP.v04r01.nc raw NOAA IBTrACS (Western North Pacific)
│   └── processed/           train/validation/test .npz, scalers, metadata
├── src/
│   ├── data/                filtering, features (A/B/C), windowing, scaling, geometry, dataset
│   ├── models/              RNN/GRU/LSTM, Transformer, direct and recursive heads, factory
│   ├── training/            trainer (Huber loss, early stopping), inference, seeding
│   └── evaluation/          Haversine metrics (MTE, ADE, FDE), analysis, report figures
├── scripts/
│   ├── preprocess.py        raw data -> processed windows
│   ├── train.py             train one model
│   ├── evaluate.py          evaluate one checkpoint
│   ├── complete_exp.py      train/evaluate all 24 configurations
│   ├── make_report_figures.py  report figures and source tables
│   ├── run_experiments.py   main / ablation / movement experiments
│   ├── compare_transformer.py  Transformer vs LSTM on identical windows
│   ├── visualize_predictions.py  plot forecasts on real storms
│   ├── export_demo_data.py  build demo/public/data/storms.json
│   ├── demo_models.py       minimal example with a synthetic batch
│   └── eda/                 exploratory data analysis
├── experiments/             checkpoints/ (24 models), results/ (CSV), figures/, report.md
├── EDA/                     EDA figures, tables, report
├── demo/                    offline web demo
├── docs/                    pipeline, preprocessing, model and evaluation notes
└── tests/                   unit tests (pytest)
```

## 6. Notes

- **Inputs:** only past positions (and motion features derived from them) are used.
  Wind and pressure are not used because more than 70 % of the WMO values are missing.
- **Metrics:** errors are Haversine distances in km. MTE is the mean error at one lead time,
  ADE is the mean over the 8 lead times, FDE is the error at +48 h.
- **Limitations:** a single random seed, track-only inputs, and post-season best-track data.
  See the report for details.
- **Data credit:** IBTrACS v04r01, NOAA National Centers for Environmental Information.
- **More documentation:** `docs/pipeline_guide.md` (in Vietnamese), `docs/preprocessing_report.md`,
  `docs/models.md`, `docs/evaluation.md`, `EDA/report.md` and `experiments/report.md`.
