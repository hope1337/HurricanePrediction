
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.evaluator import (
    assert_consistent_samples,
    evaluate_trajectories,
)
from src.training.inference import predict_split


def evaluate_checkpoint(
    checkpoint: str,
    split_path: Path,
    device: str,
    batch_size: int,
) -> tuple[dict, dict]:
    prediction = predict_split(
        checkpoint,
        str(split_path),
        device=device,
        batch_size=batch_size,
    )

    metrics = evaluate_trajectories(
        prediction["positions"],
        prediction["targets"],
        prediction["sid"],
        prediction["sample_id"],
    )

    return prediction, metrics


def extract_metrics(result: dict) -> dict[str, float]:
    metrics = {
        "ADE": float(result["ade_km"]),
        "FDE": float(result["fde_km"]),
    }

    for hour, value in zip(
        result["horizon_hours"],
        result["mte_full_km"],
    ):
        metrics[f"MTE_{hour}h"] = float(value)

    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare Transformer and LSTM trajectory prediction."
    )

    parser.add_argument("--transformer", required=True)
    parser.add_argument("--lstm", required=True)
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=None)

    args = parser.parse_args()

    split_path = Path(args.processed_dir) / f"{args.split}.npz"

    transformer_pred, transformer_result = evaluate_checkpoint(
        args.transformer,
        split_path,
        args.device,
        args.batch_size,
    )

    lstm_pred, lstm_result = evaluate_checkpoint(
        args.lstm,
        split_path,
        args.device,
        args.batch_size,
    )

    for prediction, expected_arch in (
        (transformer_pred, "transformer"),
        (lstm_pred, "lstm"),
    ):
        config = prediction["config"]

        if config["architecture"] != expected_arch:
            raise ValueError(
                f"Expected {expected_arch} checkpoint, got {config['architecture']}"
            )

        if config["strategy"] != "direct":
            raise ValueError("Both models must use direct forecasting")

    transformer_feature = transformer_pred["config"].get("feature_config", "C")
    lstm_feature = lstm_pred["config"].get("feature_config", "C")

    if transformer_feature != lstm_feature:
        raise ValueError("Models must use the same feature configuration")

    assert_consistent_samples(
        transformer_pred["sample_id"],
        lstm_pred["sample_id"],
        "Transformer",
        "LSTM",
    )

    if not np.array_equal(transformer_pred["sid"], lstm_pred["sid"]):
        raise ValueError("Storm IDs do not match")

    if not np.array_equal(transformer_pred["targets"], lstm_pred["targets"]):
        raise ValueError("Ground-truth trajectories do not match")

    transformer_metrics = extract_metrics(transformer_result)
    lstm_metrics = extract_metrics(lstm_result)

    delta = {
        name: transformer_metrics[name] - lstm_metrics[name]
        for name in transformer_metrics
    }

    print(f"\nSplit: {args.split}")
    print(f"Feature configuration: {transformer_feature}")
    print(f"Samples: {transformer_result['n_windows']}")
    print(f"Storms: {transformer_result['n_storms']}")

    print(
        f"Parameters: Transformer={transformer_pred['n_params']}, "
        f"LSTM={lstm_pred['n_params']}"
    )

    print()
    print(
        f"{'Metric':<15}"
        f"{'Transformer':>16}"
        f"{'LSTM':>16}"
        f"{'Delta (T-L)':>16}"
    )
    print("-" * 63)

    for name in transformer_metrics:
        print(
            f"{name:<15}"
            f"{transformer_metrics[name]:>16.2f}"
            f"{lstm_metrics[name]:>16.2f}"
            f"{delta[name]:>+16.2f}"
        )

    if args.out:
        report = {
            "split": args.split,
            "feature_config": transformer_feature,
            "n_windows": transformer_result["n_windows"],
            "n_storms": transformer_result["n_storms"],
            "parameters": {
                "transformer": transformer_pred["n_params"],
                "lstm": lstm_pred["n_params"],
            },
            "metrics_km": {
                "transformer": transformer_metrics,
                "lstm": lstm_metrics,
            },
            "delta_km": delta,
        }

        output_path = Path(args.out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print(f"\nSaved comparison to {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
