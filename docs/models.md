# Model Architectures and Forecasting Strategies

## 1. Overview

This project compares four deep learning architectures for
tropical cyclone trajectory forecasting:

- Recurrent Neural Network (RNN)
- Gated Recurrent Unit (GRU)
- Long Short-Term Memory (LSTM)
- Transformer Encoder

Each architecture is evaluated using two forecasting strategies
and three feature settings, resulting in 24 experimental
configurations.

## 2. Input Representation

Each model receives five historical feature vectors covering
the previous 24 hours, including the forecast initialization time.

| Setting | Input Features | Input Size |
|---|---|---:|
| A | Latitude, longitude | 2 |
| B | Latitude, longitude, speed, sin(direction), cos(direction) | 5 |
| C | Latitude, longitude, eastward velocity, northward velocity | 4 |

The input tensor has shape `[B, 5, D]`, where B is the batch
size and D is the feature dimension.

All input features are normalized using training-set statistics
to reduce the effect of different numerical scales.

## 3. Model Architectures

### 3.1 Recurrent Neural Network (RNN)

The RNN processes historical observations sequentially and
maintains a hidden state that represents previous information.

The model uses a tanh activation function and two recurrent layers.

The final hidden state of the last layer is passed to the
forecasting head.

### 3.2 Gated Recurrent Unit (GRU)

The GRU extends the standard RNN by introducing two gates:

- Reset gate
- Update gate

These gates control how historical information is retained
and updated during sequence processing.

Under the same hidden-size configuration, the GRU has fewer
trainable parameters than the LSTM.

### 3.3 Long Short-Term Memory (LSTM)

The LSTM uses a cell state and three main gates:

- Input gate
- Forget gate
- Output gate

These components control the storage and transfer of information
across time steps.

The final hidden state is used as the sequence representation
for trajectory forecasting.

### 3.4 Transformer Encoder

The Transformer uses self-attention to capture relationships
between historical observations without recurrent connections.

The implemented architecture includes:

- Linear input projection.
- Sinusoidal positional encoding.
- Two Transformer Encoder layers.
- Four attention heads.
- Feedforward dimension of 64.
- GELU activation.
- Layer normalization.
- Dropout of 0.1.

Positional encoding provides information about the temporal
order of historical observations.

The final token representation is normalized and passed
to the forecasting head.

The Transformer only receives observed historical positions
and their corresponding features. Future target observations
are not included in the input sequence.

Implementation: `src/models/transformer.py`.

## 4. Forecasting Strategies

### 4.1 Direct Forecasting

The Direct strategy predicts the complete future trajectory
in a single forward pass.

The forecasting head maps the hidden representation to eight
eastward and northward displacement pairs.

```text
Input:       [B, 5, D]
Backbone:    [B, 64]
Output:      [B, 8, 2]
```

Each displacement is expressed in kilometres relative to
the last observed geographical position.

The displacement vectors are converted into latitude
and longitude using geodesic coordinate decoding.

Advantages:

- Generates all forecast horizons simultaneously.
- Does not depend on previous predicted positions.
- Avoids recursive feedback of prediction errors.

### 4.2 Recursive Forecasting

The Recursive strategy predicts a single six-hour displacement.

```text
Input:       [B, 5, D]
Backbone:    [B, 64]
Output:      [B, 2]
```

During inference, the model performs the following steps:

1. Predict the next displacement.
2. Convert the displacement into geographical coordinates.
3. Reconstruct the required motion features.
4. Normalize the reconstructed features.
5. Update the input window.
6. Repeat until eight future positions are generated.

The Recursive strategy requires the training-fitted scaler.

All four architectures support Recursive forecasting.

During training, Recursive models use teacher-forced one-step
targets. During validation and testing, they use complete
autoregressive rollouts.

A major limitation is that errors from earlier predictions
may affect later forecast steps.

## 5. Model Configuration

| Parameter | Value |
|---|---|
| Hidden size | 64 |
| Number of layers | 2 |
| Dropout | 0.1 |
| Forecast steps | 8 |
| Forecast interval | 6 hours |
| Recurrent direction | Unidirectional |
| RNN activation | tanh |
| Transformer attention heads | 4 |
| Transformer feedforward dimension | 64 |
| Transformer activation | GELU |

The models share the same input settings, forecasting horizons
and linear output-head design.

However, their parameter counts are different because their
internal structures are different.

## 6. Trainable Parameters

The parameter counts for Setting C are:

| Architecture | Direct | Recursive |
|---|---:|---:|
| RNN | 13840 | 12930 |
| GRU | 39440 | 38530 |
| LSTM | 52240 | 51330 |
| Transformer | 51920 | 51010 |

The difference between Direct and Recursive parameter counts
comes from their different forecasting-head dimensions.

Direct predicts 16 output values, while Recursive predicts
two output values at each step.

## 7. Input and Output Representation

| Representation | Shape | Units |
|---|---|---|
| Input features | `[B, 5, D]` | Normalized |
| Direct output | `[B, 8, 2]` | East/north displacement (km) |
| Recursive one-step output | `[B, 2]` | East/north displacement (km) |
| Decoded prediction | `[B, 8, 2]` | Latitude and longitude |
| Ground truth | `[B, 8, 2]` | Latitude and longitude |

Direct displacements are measured relative to the forecast
initialization position.

Recursive displacements are measured relative to the preceding
position.

Both strategies produce the same geographical output shape
after coordinate decoding.

## 8. Code Structure

| File | Description |
|---|---|
| `src/models/recurrent.py` | RNN, GRU and LSTM backbones |
| `src/models/transformer.py` | Transformer Encoder backbone |
| `src/models/heads.py` | Forecasting heads |
| `src/models/forecasting.py` | Direct decoding and Recursive rollout |
| `src/models/factory.py` | Model construction and parameter counting |

## 9. Model Construction

The following example creates a Transformer Direct model
using Setting C:

```python
from src.models.factory import build_model, count_parameters

model = build_model(
    architecture="transformer",
    strategy="direct",
    input_size=4,
)

n_params, _ = count_parameters(model)
print(n_params)
```

Recursive models additionally require a scaler and the
corresponding feature configuration.

```python
import joblib
from src.models.factory import build_model

scaler = joblib.load("data/processed/scalers.joblib")

model = build_model(
    architecture="transformer",
    strategy="recursive",
    input_size=4,
    feature_config="C",
    scaler=scaler,
)
```

## 10. Model Evaluation

All 24 configurations are evaluated using identical test windows
and geographical distance metrics.

The best checkpoint of each configuration is selected based
on validation ADE.

Transformer Direct with Setting C achieves the lowest observed
test ADE of 231.57 km and FDE of 455.77 km.

## 11. Limitations

- Different architectures have different computational costs.
- Recursive forecasting may accumulate errors.
- Teacher-forced training differs from autoregressive inference.
- The models do not use atmospheric or satellite information.
- The full experimental comparison uses a single random seed.

Further experiments are required to determine the stability
and statistical significance of the observed differences.
