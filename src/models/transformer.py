
import math

import torch
from torch import nn


class TransformerBackbone(nn.Module):
    def __init__(
        self,
        input_size: int = 4,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        nhead: int = 4,
        feedforward_size: int = 64,
        max_seq_len: int = 32,
    ):
        super().__init__()

        if min(input_size, hidden_size, num_layers, nhead, feedforward_size, max_seq_len) <= 0:
            raise ValueError("Model dimensions must be positive")

        if hidden_size % nhead != 0:
            raise ValueError("hidden_size must be divisible by nhead")

        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.input_projection = nn.Linear(input_size, hidden_size)

        positions = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, hidden_size, 2, dtype=torch.float32)
            * (-math.log(10000.0) / hidden_size)
        )

        encoding = torch.zeros(1, max_seq_len, hidden_size)
        encoding[0, :, 0::2] = torch.sin(positions * frequencies)
        encoding[0, :, 1::2] = torch.cos(positions * frequencies)

        self.register_buffer(
            "positional_encoding",
            encoding,
            persistent=False,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=nhead,
            dim_feedforward=feedforward_size,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        self.output_norm = nn.LayerNorm(hidden_size)

        for layer in self.encoder.layers:
            for parameter in layer.parameters():
                if parameter.dim() > 1:
                    nn.init.xavier_uniform_(parameter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.size(-1) != self.input_size:
            raise ValueError(
                f"Expected [B, T, {self.input_size}], got {tuple(x.shape)}"
            )

        seq_len = x.size(1)

        if not 1 <= seq_len <= self.positional_encoding.size(1):
            raise ValueError("Sequence length is outside supported range")

        x = self.input_projection(x)

        x = x + self.positional_encoding[:, :seq_len].to(dtype=x.dtype)

        x = self.encoder(x)

        return self.output_norm(x[:, -1, :])
