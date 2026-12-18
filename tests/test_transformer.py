
import pytest
import torch

from src.models.factory import build_model, count_parameters
from src.training.trainer import load_checkpoint


@pytest.mark.parametrize("input_size", [2, 4, 5])
@pytest.mark.parametrize("batch_size", [1, 8])
def test_transformer_output_shape(input_size, batch_size):
    model = build_model(
        architecture="transformer",
        strategy="direct",
        input_size=input_size,
    )

    model.eval()

    x = torch.randn(batch_size, 5, input_size)

    with torch.no_grad():
        output = model(x)

    assert output.shape == (batch_size, 8, 2)
    assert torch.isfinite(output).all()


def test_transformer_gradients():
    model = build_model(
        architecture="transformer",
        strategy="direct",
        input_size=4,
    )

    model.train()

    x = torch.randn(8, 5, 4)
    output = model(x)

    loss = output.square().mean()
    loss.backward()

    for parameter in model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()


def test_transformer_uses_temporal_order():
    torch.manual_seed(42)

    model = build_model(
        architecture="transformer",
        strategy="direct",
        input_size=4,
    )

    model.eval()

    x = torch.randn(4, 5, 4)

    with torch.no_grad():
        original = model(x)
        reversed_sequence = model(x.flip(dims=[1]))

    assert not torch.allclose(original, reversed_sequence)


def test_transformer_parameter_count():
    model = build_model(
        architecture="transformer",
        strategy="direct",
        input_size=4,
    )

    count, _ = count_parameters(model)

    assert count == 51920



def test_transformer_recursive_strategy():
    model = build_model(
        architecture="transformer",
        strategy="recursive",
        input_size=4,
        feature_config="C",
        scaler={
            "mean": [0.0] * 7,
            "scale": [1.0] * 7,
        },
    )

    model.eval()
    x = torch.randn(4, 5, 4)

    with torch.no_grad():
        output = model.rollout(x)

    assert output.shape == (4, 8, 2)
    assert torch.isfinite(output).all()


def test_transformer_checkpoint_loading(tmp_path):
    torch.manual_seed(42)

    config = {
        "architecture": "transformer",
        "strategy": "direct",
        "input_size": 4,
        "hidden_size": 64,
        "num_layers": 2,
        "dropout": 0.1,
        "forecast_steps": 8,
        "feature_config": "C",
    }

    model = build_model(
        architecture="transformer",
        strategy="direct",
        input_size=4,
    )

    model.eval()

    checkpoint_path = tmp_path / "transformer.pt"

    torch.save(
        {
            "config": config,
            "model_state": model.state_dict(),
            "scaler": {
                "mean": [0.0] * 7,
                "scale": [1.0] * 7,
            },
        },
        checkpoint_path,
    )

    restored_model, _ = load_checkpoint(
        checkpoint_path,
        device="cpu",
    )

    x = torch.randn(4, 5, 4)

    with torch.no_grad():
        expected = model(x)
        actual = restored_model(x)

    torch.testing.assert_close(expected, actual)
