
from __future__ import annotations

from torch import nn

from .forecasting import DirectForecaster, RecursiveForecaster
from .heads import DirectDisplacementHead, OneStepDisplacementHead
from .recurrent import ARCHITECTURES as RECURRENT_ARCHITECTURES
from .recurrent import RecurrentBackbone
from .transformer import TransformerBackbone


ARCHITECTURES = (*RECURRENT_ARCHITECTURES, "transformer")
STRATEGIES = ("direct", "recursive")

BASELINE = {
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.1,
    "forecast_steps": 8,
}


def count_parameters(model: nn.Module) -> tuple[int, dict]:
    counts: dict[str, int] = {}

    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            module_name = name.rsplit(".", 1)[0]
            counts[module_name] = (
                counts.get(module_name, 0) + parameter.numel()
            )

    return sum(counts.values()), counts


def build_model(
    architecture: str = "lstm",
    strategy: str = "direct",
    input_size: int = 4,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.1,
    forecast_steps: int = 8,
    scaler: dict | None = None,
    feature_config: str = "C",
    interval_hours: float = 6.0,
) -> nn.Module:
    arch = architecture.lower()
    strat = strategy.lower()

    if arch not in ARCHITECTURES:
        raise ValueError(
            f"architecture must be one of {ARCHITECTURES}, got {architecture!r}"
        )

    if strat not in STRATEGIES:
        raise ValueError(
            f"strategy must be one of {STRATEGIES}, got {strategy!r}"
        )

    if arch == "transformer":
        if strat != "direct":
            raise ValueError(
                "Transformer currently supports only the direct strategy"
            )

        backbone = TransformerBackbone(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
    else:
        backbone = RecurrentBackbone(
            architecture=arch,
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )

    if strat == "direct":
        head = DirectDisplacementHead(
            hidden_size=hidden_size,
            forecast_steps=forecast_steps,
        )

        return DirectForecaster(backbone, head)

    if scaler is None:
        raise ValueError(
            "strategy='recursive' requires the training-fitted scaler dict"
        )

    head = OneStepDisplacementHead(hidden_size)

    return RecursiveForecaster(
        backbone=backbone,
        head=head,
        scaler=scaler,
        config=feature_config,
        forecast_steps=forecast_steps,
        interval_hours=interval_hours,
    )
