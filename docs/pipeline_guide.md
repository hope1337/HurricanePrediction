# Tropical Cyclone Trajectory Forecasting Pipeline

## 1. Research Objective

This project aims to predict tropical cyclone trajectories in the
Western North Pacific over the next 48 hours using historical track
data from NOAA IBTrACS v04r01.

The study compares three experimental factors:

- Four model architectures: RNN, GRU, LSTM and Transformer.
- Two forecasting strategies: Direct and Recursive.
- Three input feature settings: A, B and C.

The combination of these factors produces 24 experimental configurations.

## 2. Overall Pipeline

```text
Raw IBTrACS Data
    → Exploratory Data Analysis
    → Data Preprocessing
    → Feature Engineering
    → Sliding Window Generation
    → Feature Normalization
    → Model Training
    → Validation and Checkpoint Selection
    → Test Evaluation
    → Result Visualization
```

The pipeline converts historical tropical cyclone observations into
training samples, generates future trajectory predictions and evaluates
their geographical accuracy.

## 3. Data Preprocessing

The original dataset is stored in:

`data/IBTrACS.WP.v04r01.nc`

The preprocessing procedure includes the following steps:

1. Select tropical cyclones from 1980 to 2024.
2. Retain observations within the Western Pacific basin (WP).
3. Retain main tracks and exclude provisional and secondary tracks.
4. Select observations at 00:00, 06:00, 12:00 and 18:00 UTC.
5. Remove invalid coordinates and duplicate observations.
6. Divide tracks into continuous segments with six-hour intervals.
7. Split the dataset according to storm season.
8. Generate sliding windows and normalize input features.

The original dataset remains unchanged throughout this process.

### 3.1 Dataset Splitting

| Dataset | Period | Storms | Windows |
|---|---|---:|---:|
| Training | 1980–2016 | 1078 | 27719 |
| Validation | 2017–2020 | 118 | 2499 |
| Testing | 2021–2024 | 98 | 2207 |
| Total | 1980–2024 | 1294 | 32425 |

Storm identifiers are separated across the three datasets to prevent
the same storm from appearing in different splits.

The training set is used to learn model parameters, the validation
set is used for checkpoint selection, and the test set is used for
final performance evaluation.

## 4. Sliding Window Generation

Each forecast window contains 14 consecutive observations:

- One additional historical position at t−30h.
- Five input positions from t−24h to t.
- Eight future positions from t+6h to t+48h.

The additional historical position is required to calculate the motion
features of the first input time step.

For a continuous segment containing L observations, the number of
available windows is max(0, L−13).

The input and target dimensions are:

- Input: `[N, 5, D]`
- Target: `[N, 8, 2]`

N represents the number of samples, while D represents the number
of input features.

## 5. Feature Engineering

Three feature settings are examined to investigate the effects of
additional motion information.

| Setting | Input Features | Dimension |
|---|---|---:|
| A | Latitude and longitude | 2 |
| B | Latitude, longitude, speed, sin(direction), cos(direction) | 5 |
| C | Latitude, longitude, eastward velocity, northward velocity | 4 |

Motion features are calculated from consecutive historical positions
instead of directly using the original STORM_SPEED and STORM_DIR
variables. This reduces the risk of future information leakage.

The velocity components are calculated as follows:

```text
Speed = Distance / Time difference

Eastward velocity  = Speed × sin(Direction)
Northward velocity = Speed × cos(Direction)
```

Distances and directions are calculated using WGS84 geodesic methods,
with a spherical fallback when pyproj is unavailable.

Wind speed and atmospheric pressure are not included as model inputs
because the corresponding WMO variables contain a high percentage
of missing values.

### 5.1 Feature Normalization

Input features are standardized using Z-score normalization:

```text
x_normalized = (x − mean_train) / std_train
```

The mean and standard deviation are calculated using the training
dataset only.

The same normalization parameters are applied to the validation and
test datasets. Target values are not normalized.

## 6. Model Architectures

Four model architectures are implemented:

| Model | Main Characteristic |
|---|---|
| RNN | Recurrent hidden states |
| GRU | Reset and update gates |
| LSTM | Cell states and memory gates |
| Transformer | Self-attention and positional encoding |

All architectures use a hidden size of 64, two layers and a
dropout rate of 0.1.

The Transformer additionally uses four attention heads, sinusoidal
positional encoding, a feedforward dimension of 64 and GELU activation.

Each architecture produces a sequence representation that is passed
to a forecasting head.

## 7. Forecasting Strategies

### 7.1 Direct Forecasting

Direct forecasting predicts all eight future displacement vectors
in a single forward pass.

Each displacement is measured relative to the last observed position.

```text
Historical Input
    → Model Backbone
    → Eight Displacement Vectors
    → Eight Geographical Positions
```

The predicted output has shape `[B, 8, 2]`.

### 7.2 Recursive Forecasting

Recursive forecasting predicts one six-hour displacement at a time.

The predicted position is used to update the input sequence before
generating the next prediction.

```text
Historical Input
    → One-Step Prediction
    → Coordinate Decoding
    → Feature Reconstruction
    → Normalization
    → Updated Input
    → Repeat for Eight Steps
```

Recursive models are trained using teacher-forced one-step examples.

During validation and testing, they perform complete eight-step
autoregressive rollouts without using future ground-truth positions.

This strategy may accumulate prediction errors over longer
forecast horizons.

## 8. Model Training

The main training settings are:

| Hyperparameter | Value |
|---|---|
| Hidden size | 64 |
| Number of layers | 2 |
| Dropout | 0.1 |
| Batch size | 64 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Huber Loss |
| Huber delta | 50 km |
| Maximum epochs | 100 |
| Early stopping patience | 15 |
| Gradient clipping | 1.0 |
| Random seed | 0 |

Direct models are trained to predict all eight displacement vectors.

Recursive models are trained using eight one-step examples derived
from each original forecast window. These examples overlap and
are therefore not fully independent.

The best checkpoint for each configuration is selected based
on the lowest validation Average Displacement Error (ADE).

## 9. Evaluation Metrics

The geographical error between predicted and observed positions
is calculated using the Haversine distance.

Three main evaluation metrics are used:

- Mean Track Error (MTE): average error at a specific forecast horizon.
- Average Displacement Error (ADE): average error across all eight horizons.
- Final Displacement Error (FDE): average error at the final horizon (+48h).

All metrics are measured in kilometres.

Lower values indicate better forecasting performance.

Every configuration is evaluated using the same 2,207 test windows
from 98 storms.

## 10. Experimental Results

Transformer Direct with Setting C achieves the lowest test ADE
and FDE among the 24 configurations.

| Metric | Result |
|---|---:|
| MTE +6h | 38.91 km |
| MTE +12h | 82.38 km |
| MTE +24h | 189.42 km |
| MTE +48h | 455.77 km |
| ADE | 231.57 km |
| FDE | 455.77 km |

The results show that Direct forecasting generally performs better
at longer forecast horizons, while Recursive forecasting often
provides lower errors at shorter horizons.

Additional motion features improve some configurations but do
not consistently improve every model.

The complete results are available in:

[Full Experimental Results](../experiments/figures/final_report/figure_source_metrics.csv)

## 11. Running the Pipeline

Run all commands from the repository root after installing
the required dependencies.

### Preprocess the Data

```bash
python scripts/preprocess.py --config configs/data.yaml
```

### Train a Model

```bash
python scripts/train.py --model transformer --strategy direct --feature C
```

### Evaluate a Checkpoint

```bash
python scripts/evaluate.py --checkpoint experiments/checkpoints/transformer_direct_C_s0/best.pt --split test
```

### Run All 24 Configurations

```bash
python scripts/complete_exp.py
```

Existing checkpoints are reused. Training is performed when
the required checkpoint is missing.

### Generate Final Report Figures

```bash
python scripts/make_report_figures.py
```

### Run Unit Tests

```bash
python -m pytest tests/ -q
```

## 12. Limitations

- The full experimental comparison uses a single random seed.
- The models only use historical track and motion information.
- Atmospheric fields and satellite images are not included.
- Overlapping forecast windows are statistically correlated.
- Recursive forecasts may accumulate prediction errors.
- Historical best-track data may differ from information available
  during real-time operational forecasting.

Therefore, the results describe historical trajectory forecasting
performance rather than operational forecasting accuracy.
