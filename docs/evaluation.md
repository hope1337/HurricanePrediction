# Evaluation Metrics for Tropical Cyclone Trajectory Forecasting

## 1. Overview

This project evaluates the geographical accuracy of tropical
cyclone trajectory predictions.

The evaluation includes 24 configurations based on:

- Four architectures: RNN, GRU, LSTM and Transformer.
- Two forecasting strategies: Direct and Recursive.
- Three feature settings: A, B and C.

All configurations are evaluated using the same 2,207 test
windows from 98 tropical cyclones during 2021–2024.

## 2. Haversine Distance

The Haversine distance is used to measure the geographical
error between predicted and observed cyclone positions.

Unlike Euclidean distance calculated directly from latitude
and longitude, the Haversine formula considers the curvature
of the Earth.

The distance is calculated as follows:

```text
a = sin²(Δφ/2) + cos(φ1) × cos(φ2) × sin²(Δλ/2)

d = 2R × arcsin(sqrt(clip(a, 0, 1)))
```

Where:

- φ1 and φ2 are latitudes in radians.
- Δφ is the latitude difference.
- Δλ is the longitude difference.
- R is the mean Earth radius (6371.0088 km).
- d is the geographical distance in kilometres.

Longitude differences are wrapped to handle geographical
coordinate boundaries correctly.

## 3. Forecast Horizons

Each model predicts eight future cyclone positions at
six-hour intervals.

| Forecast Step | Lead Time |
|---|---|
| Step 1 | +6h |
| Step 2 | +12h |
| Step 3 | +18h |
| Step 4 | +24h |
| Step 5 | +30h |
| Step 6 | +36h |
| Step 7 | +42h |
| Step 8 | +48h |

All eight horizons are retained during evaluation.

The main experimental tables report the +6h, +12h,
+24h and +48h forecasting errors.

## 4. Main Evaluation Metrics

Let N represent the number of forecast windows, H represent
the number of forecast steps, and d(i,k) represent the Haversine
error of sample i at forecast step k.

### 4.1 Mean Track Error (MTE)

MTE measures the average geographical error at a specific
forecast horizon.

```text
MTE(k) = (1/N) × sum_i d(i,k)
```

This metric describes forecasting performance at different
lead times.

### 4.2 Average Displacement Error (ADE)

ADE measures the average geographical error across all
samples and forecast steps.

```text
ADE = (1/(N × H)) × sum_i sum_k d(i,k)
```

In this project, H = 8.

ADE provides an overall measurement of trajectory forecasting
performance and is used for validation-based checkpoint selection.

### 4.3 Final Displacement Error (FDE)

FDE measures the average geographical error at the final
forecast step.

```text
FDE = (1/N) × sum_i d(i,H)
```

Since the maximum prediction horizon is 48 hours:

```text
FDE = MTE(+48h)
```

This relationship holds when both metrics use the same
valid forecast samples.

## 5. Additional Statistical Metrics

The evaluation also calculates:

- Median error: the 50th percentile of prediction errors.
- P90 error: the 90th percentile of prediction errors.
- Per-storm average ADE.
- Per-window prediction errors.

These measurements provide additional information about
the distribution of prediction errors.

Historical P90 errors are used to construct illustrative
uncertainty regions in the web demonstration. These regions
should not be interpreted as independently calibrated
probabilistic forecasts.

## 6. Evaluation Procedure

Each trained model produces eight predicted geographical
positions with shape `[N, 8, 2]`.

For Direct forecasting, predicted displacement vectors
are converted into geographical coordinates relative to
the forecast initialization position.

For Recursive forecasting, geographical predictions are
generated through eight consecutive autoregressive steps.

The evaluation procedure is:

1. Load the selected model checkpoint.
2. Load the corresponding input feature setting.
3. Generate the complete predicted trajectory.
4. Calculate Haversine errors against ground-truth positions.
5. Calculate MTE, ADE and FDE.
6. Save results for further comparison and analysis.

## 7. Fair Model Comparison

All configurations share:

- The same training, validation and test splits.
- The same forecast initialization cases.
- The same ground-truth trajectories.
- The same prediction horizons.
- The same evaluation metrics.

When generating the final report, the evaluation pipeline
checks sample identifiers, storm identifiers, checkpoint
configurations, prediction shapes and ground-truth coordinates.

These checks ensure that model comparisons use consistent
forecast samples.

The primary metrics use per-window averaging. Storms with
longer tracks may contribute more windows and therefore have
greater influence on the overall results.

Per-storm summaries are also provided to support additional
analysis.

## 8. Movement Analysis

Forecast windows are classified according to historical
cyclone movement.

| Movement Group | Classification Rule |
|---|---|
| Straight-moving | Maximum bearing change ≤ 30° |
| Turning | Maximum bearing change > 30° |
| Ambiguous | Mean historical speed < 5 km/h |

The ambiguous condition takes priority over the bearing-based
classification.

The test dataset contains:

| Movement Group | Number of Windows |
|---|---:|
| Straight-moving | 1475 |
| Turning | 707 |
| Ambiguous | 25 |
| Total | 2207 |

The classification only uses historical observations and does
not use future target positions.

The movement groups have different sample sizes. Therefore,
their results should be interpreted as descriptive comparisons.

## 9. Evaluation Results

Transformer Direct with Setting C achieves the lowest
test ADE and FDE among the 24 configurations.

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

The overall performance is:

- ADE: 231.57 km
- FDE: 455.77 km

Complete evaluation results are available in:

[Full Experimental Results](../experiments/figures/final_report/figure_source_metrics.csv)

## 10. Error Handling

The evaluator checks:

- Prediction and target dimensions.
- Invalid latitude values.
- Non-finite geographical coordinates.
- Duplicate sample identifiers.
- Inconsistent sample ordering during model comparison.

The metric aggregation functions support explicit validity masks
for error arrays and report the number of contributing samples.

The geographical coordinate evaluator rejects non-finite
coordinates before calculating pairwise distances.

## 11. Implementation

| File | Description |
|---|---|
| `src/data/geometry.py` | Geodesic and Haversine calculations |
| `src/evaluation/metrics.py` | Evaluation metric functions |
| `src/evaluation/evaluator.py` | Evaluation interface |
| `src/evaluation/analysis.py` | Movement classification and error analysis |
| `src/evaluation/report_figures.py` | Final experimental figures |
| `scripts/evaluate.py` | Checkpoint evaluation |
| `scripts/make_report_figures.py` | Full evaluation and visualization |

## 12. Reproducing the Evaluation

Evaluate a trained model:

```bash
python scripts/evaluate.py --checkpoint experiments/checkpoints/transformer_direct_C_s0/best.pt --split test
```

Evaluate all 24 configurations:

```bash
python scripts/complete_exp.py
```

Generate the final report figures:

```bash
python scripts/make_report_figures.py
```

Run evaluation unit tests:

```bash
python -m pytest tests/test_metrics.py -q
```

## 13. Limitations

Forecast windows from the same storm may overlap and are
therefore statistically correlated.

The full experimental comparison uses a single random seed.

The evaluation measures performance on historical best-track
observations and does not establish operational forecasting skill.

Additional experiments are required to examine statistical
significance and generalization to unseen forecasting conditions.
