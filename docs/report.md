# Experimental Report — Tropical Cyclone Trajectory Forecasting

## 1. Research Objective

This study investigates the effectiveness of different deep
learning architectures, forecasting strategies and input feature
settings for tropical cyclone trajectory prediction in the
Western North Pacific.

The main objectives are:

- Compare RNN, GRU, LSTM and Transformer architectures.
- Evaluate Direct and Recursive forecasting strategies.
- Investigate the effects of additional motion features.
- Analyze prediction errors at different forecast horizons.
- Examine model performance under different movement conditions.

## 2. Experimental Design

The study evaluates three experimental factors.

| Factor | Configurations |
|---|---|
| Model architecture | RNN, GRU, LSTM, Transformer |
| Forecasting strategy | Direct, Recursive |
| Feature setting | A, B, C |

Total experimental configurations:

```text
4 architectures × 2 strategies × 3 feature settings = 24 configurations
```

All configurations use the same dataset splits, forecast
horizons and evaluation metrics.

## 3. Dataset

The experiments use NOAA IBTrACS v04r01 data from the
Western Pacific basin.

The selected study period is 1980–2024.

| Dataset | Period | Storms | Forecast Windows |
|---|---|---:|---:|
| Training | 1980–2016 | 1078 | 27719 |
| Validation | 2017–2020 | 118 | 2499 |
| Testing | 2021–2024 | 98 | 2207 |
| Total | 1980–2024 | 1294 | 32425 |

Every model receives five historical feature vectors and
predicts eight future positions at six-hour intervals.

The maximum forecast horizon is 48 hours.

## 4. Input Feature Settings

Three input settings are considered.

| Setting | Features | Input Size |
|---|---|---:|
| A | Latitude and longitude | 2 |
| B | Latitude, longitude, speed and direction encoding | 5 |
| C | Latitude, longitude, eastward and northward velocity | 4 |

Setting A provides a position-only reference.

Settings B and C introduce additional motion information
calculated from historical observations.

All input features are normalized using training-set statistics.

## 5. Training Configuration

The main training parameters are:

| Hyperparameter | Value |
|---|---|
| Hidden size | 64 |
| Number of layers | 2 |
| Dropout | 0.1 |
| Batch size | 64 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0 |
| Loss function | Huber Loss |
| Huber delta | 50 km |
| Maximum epochs | 100 |
| Early stopping patience | 15 |
| Gradient clipping | 1.0 |
| Random seed | 0 |

A learning rate scheduler reduces the learning rate when
validation performance stops improving.

The best checkpoint for each configuration is selected
according to the lowest validation ADE.

Direct models are trained to predict all eight displacement
vectors simultaneously.

Recursive models are trained using one-step teacher-forced
examples and evaluated through eight-step autoregressive rollouts.

Training configurations, parameter counts, validation histories
and environment information are recorded in the checkpoint folders.

## 6. Evaluation Metrics

The following metrics are used:

- Mean Track Error (MTE)
- Average Displacement Error (ADE)
- Final Displacement Error (FDE)

All metrics are calculated using Haversine distances between
predicted and observed geographical positions.

Results are reported in kilometres, with lower values
indicating better performance.

ADE is averaged across all eight prediction horizons.

FDE is equivalent to the Mean Track Error at +48 hours
when calculated on the same samples.

## 7. Full Experimental Results

The following table presents the test results of all
24 configurations.

All values are measured in kilometres.

| Model | Strategy | Setting | MTE +6h | MTE +12h | MTE +24h | FDE (+48h) | ADE |
|---|---|---|---:|---:|---:|---:|---:|
| RNN | Direct | A | 50.22 | 102.66 | 222.44 | 509.55 | 265.13 |
| RNN | Direct | B | 43.58 | 90.45 | 202.69 | 479.43 | 245.78 |
| RNN | Direct | C | 43.50 | 90.05 | 202.49 | 479.05 | 245.47 |
| RNN | Recursive | A | 38.39 | 83.20 | 198.56 | 492.15 | 246.06 |
| RNN | Recursive | B | 38.96 | 83.73 | 199.74 | 506.17 | 250.31 |
| RNN | Recursive | C | 38.28 | 82.61 | 195.53 | 493.44 | 244.64 |
| GRU | Direct | A | 43.36 | 90.15 | 200.78 | 479.12 | 244.16 |
| GRU | Direct | B | 45.93 | 94.53 | 208.86 | 487.44 | 251.58 |
| GRU | Direct | C | 45.38 | 93.12 | 205.20 | 482.11 | 248.19 |
| GRU | Recursive | A | 38.04 | 82.37 | 197.20 | 500.52 | 247.29 |
| GRU | Recursive | B | 38.33 | 82.64 | 195.82 | 490.45 | 243.98 |
| GRU | Recursive | C | 38.32 | 82.71 | 197.25 | 504.93 | 248.45 |
| LSTM | Direct | A | 44.48 | 91.99 | 202.99 | 472.79 | 244.11 |
| LSTM | Direct | B | 45.49 | 94.04 | 209.28 | 492.14 | 253.03 |
| LSTM | Direct | C | 45.62 | 93.71 | 206.29 | 487.43 | 250.20 |
| LSTM | Recursive | A | 38.54 | 84.21 | 203.41 | 515.31 | 254.74 |
| LSTM | Recursive | B | 38.09 | 81.83 | 193.14 | 480.17 | 239.70 |
| LSTM | Recursive | C | 38.42 | 83.10 | 197.60 | 497.23 | 246.55 |
| Transformer | Direct | A | 40.50 | 84.37 | 191.87 | 459.54 | 234.03 |
| Transformer | Direct | B | 40.03 | 83.91 | 192.15 | 460.96 | 234.69 |
| Transformer | Direct | C | 38.91 | 82.38 | 189.42 | **455.77** | **231.57** |
| Transformer | Recursive | A | 38.71 | 83.92 | 202.41 | 525.55 | 256.86 |
| Transformer | Recursive | B | 37.95 | 81.45 | 193.24 | 482.15 | 240.20 |
| Transformer | Recursive | C | 37.95 | 81.41 | 193.59 | 488.40 | 241.99 |

Source: [Full Experimental Metrics](figures/final_report/figure_source_metrics.csv).

The lowest observed test ADE and FDE are achieved by
Transformer Direct with Setting C.

The reported results represent the performance of the supplied
checkpoints on the common test dataset.

## 8. Model Architecture Comparison

Transformer Direct achieves the lowest ADE among the Direct
models for all three input settings.

Its best configuration, Setting C, achieves an ADE of
231.57 km and an FDE of 455.77 km.

Among the recurrent architectures, LSTM Recursive with
Setting B achieves the lowest ADE of 239.70 km.

These results suggest that the Transformer Encoder is effective
for modelling historical tropical cyclone trajectories.

However, the results do not establish that the Transformer
is universally superior to recurrent models.

## 9. Direct and Recursive Forecasting Comparison

The average results across the 12 configurations of each
forecasting strategy are:

| Metric | Direct (km) | Recursive (km) |
|---|---:|---:|
| MTE +6h | 43.92 | 38.33 |
| MTE +24h | 202.87 | 197.29 |
| ADE | 245.66 | 246.73 |
| FDE | 478.78 | 498.04 |

Recursive forecasting generally achieves lower errors at
shorter forecast horizons.

Direct forecasting achieves lower FDE in 10 out of 12
matched comparisons between architectures and feature settings.

This observation is consistent with the possibility of
error accumulation during recursive forecasting.

However, the experimental results alone do not prove that
error accumulation is the only cause of the performance difference.

## 10. Feature Ablation Analysis

The feature ablation experiment examines whether additional
motion information improves prediction performance.

The average ADE across the eight configurations associated
with each feature setting is:

| Setting | Average ADE (km) |
|---|---:|
| A | 249.05 |
| B | 244.91 |
| C | 244.63 |

Settings B and C achieve lower average ADE than Setting A
across the evaluated configurations.

However, the improvement is not consistent for every architecture
and forecasting strategy.

For example, LSTM Direct performs better with Setting A than
with Settings B and C.

Therefore, the effectiveness of motion features depends on
the model architecture and the forecasting strategy.

## 11. Movement-Regime Analysis

Test windows are classified using historical cyclone movement.

| Movement Group | Number of Windows |
|---|---:|
| Straight-moving | 1475 |
| Turning | 707 |
| Ambiguous or slow-moving | 25 |
| Total | 2207 |

A window is classified as ambiguous when its mean historical
speed is below 5 km/h.

Otherwise, a maximum consecutive bearing change greater
than 30 degrees indicates turning movement.

The movement analysis compares prediction errors across
these historical movement conditions.

The number of samples differs considerably between groups.
In particular, the ambiguous group contains only 25 windows.

Consequently, results for this group should be interpreted
with caution.

Complete grouped results are available in:

[Movement Analysis Metrics](figures/final_report/figure_source_movement.csv)

## 12. Forecast Horizon Analysis

Prediction errors generally increase as the forecast
horizon becomes longer.

For Transformer Direct with Setting C:

| Forecast Horizon | MTE (km) |
|---|---:|
| +6h | 38.91 |
| +12h | 82.38 |
| +18h | 132.72 |
| +24h | 189.42 |
| +30h | 251.35 |
| +36h | 316.69 |
| +42h | 385.30 |
| +48h | 455.77 |

The increasing error values indicate that longer-term
trajectory forecasting is more difficult.

## 13. Result Visualization

The final experimental figures include:

| Figure | Description |
|---|---|
| [MTE by Horizon](figures/final_report/mte_by_horizon.png) | Forecast errors across different lead times |
| [Direct vs Recursive](figures/final_report/direct_vs_recursive.png) | Forecasting strategy comparison |
| [Feature Ablation](figures/final_report/feature_ablation_heatmap.png) | Effect of input feature settings |
| [Forecasting Strategy Gap](figures/final_report/forecasting_strategy_gap.png) | Error differences between forecasting strategies |
| [Movement Analysis](figures/final_report/movement_analysis.png) | Performance under different historical movement conditions |
| [Validation ADE](figures/final_report/validation_ade.png) | Validation performance during training |
| [Trajectory Comparison](figures/final_report/trajectory_comparison_A_direct.png) | Predicted and observed cyclone trajectories |

The trajectory comparison presents representative cases selected
using the LSTM Direct Setting A reference model, including a
high-error case.

These cases are used to illustrate model behaviour rather than
replace the aggregate test evaluation.

## 14. Reproducibility

Install the required dependencies according to the repository
README before running the following commands.

### Step 1: Preprocess the Dataset

```bash
python scripts/preprocess.py --config configs/data.yaml
```

### Step 2: Run All 24 Configurations

```bash
python scripts/complete_exp.py
```

This script evaluates existing checkpoints and trains models
when their checkpoints are missing.

### Step 3: Evaluate the Best Test Configuration

```bash
python scripts/evaluate.py --checkpoint experiments/checkpoints/transformer_direct_C_s0/best.pt --split test
```

Expected results:

```text
Test windows: 2207
Test storms: 98
ADE: approximately 231.57 km
FDE: approximately 455.77 km
```

### Step 4: Generate Final Figures

```bash
python scripts/make_report_figures.py
```

### Step 5: Run Unit Tests

```bash
python -m pytest tests/ -q
```

Small numerical differences may occur due to differences
in hardware, software versions and numerical operations.

The supplied checkpoints allow evaluation without retraining.

## 15. Limitations

The main limitations of this study include:

- The full experimental comparison uses only one random seed.
- The models only use historical track and motion features.
- Atmospheric conditions and satellite images are not included.
- Overlapping forecast windows may introduce statistical dependence.
- Recursive forecasting may accumulate prediction errors.
- Different architectures have different parameter counts
  and computational costs.
- Historical best-track observations may differ from real-time
  operational forecasting information.
- Differences between models have not been tested for
  statistical significance.

Future research should consider additional atmospheric variables,
multiple random seeds, statistical uncertainty analysis and
comparisons with established forecasting methods.

## 16. Conclusion

This study compares 24 deep learning configurations for
48-hour tropical cyclone trajectory forecasting.

The experimental results show that Transformer Direct with
Setting C achieves the lowest observed test ADE and FDE.

Recursive forecasting generally provides lower short-term
prediction errors, while Direct forecasting performs better
at longer horizons in most matched comparisons.

Additional motion features improve the average performance
across selected configurations, but their effectiveness varies
between architectures and forecasting strategies.

Overall, the results demonstrate the potential of deep learning
for historical tropical cyclone trajectory forecasting.

Further research is required to improve model generalization,
evaluate statistical significance and assess operational
forecasting performance.

## 17. Result Files

The complete 24-configuration results are available in:

- [Full Metrics](figures/final_report/figure_source_metrics.csv)
- [Movement Metrics](figures/final_report/figure_source_movement.csv)
- [Trajectory Comparison Cases](figures/final_report/trajectory_comparison_A_direct_cases.csv)

The files `results/main_comparison.csv` and
`results/feature_ablation.csv` contain results from the
earlier baseline experiments and should not be interpreted
as the complete 24-configuration comparison.
