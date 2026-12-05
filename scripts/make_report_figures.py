"""Generate final-report figures without retraining any model."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


from src.evaluation.analysis import classify_movement

from src.evaluation.evaluator import (
    assert_consistent_samples,
    evaluate_trajectories,
)

from src.evaluation.report_figures import (
    MODELS,
    STRATEGIES,
    FEATURES,
    HORIZONS,
    configure_style,
    plot_mte_by_horizon,
    plot_direct_vs_recursive,
    plot_feature_ablation,
    plot_strategy_gap,
    plot_validation_ade,
    plot_movement_analysis,
    plot_trajectory_comparison,
)

from src.training.inference import predict_split


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate publication-ready test figures."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/training.yaml",
    )

    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=ROOT / "experiments/checkpoints",
    )

    parser.add_argument(
        "--test-data",
        type=Path,
        default=ROOT / "data/processed/test.npz",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments/figures/final_report",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--expected-windows",
        type=int,
        default=2207,
    )

    parser.add_argument(
        "--expected-storms",
        type=int,
        default=98,
    )

    parser.add_argument(
        "--trajectory-feature",
        choices=FEATURES,
        default="A",
    )

    parser.add_argument(
        "--trajectory-strategy",
        choices=STRATEGIES,
        default="direct",
    )

    parser.add_argument(
        "--skip-validation-curves",
        action="store_true",
    )

    parser.add_argument(
        "--skip-trajectories",
        action="store_true",
    )

    return parser.parse_args()


def resolve_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    return device


def run_tag(model, strategy, feature, seed):
    return f"{model}_{strategy}_{feature}_s{seed}"


def get_configurations():
    return list(
        itertools.product(
            MODELS,
            STRATEGIES,
            FEATURES,
        )
    )


def validate_inputs(args, configurations):
    if not args.config.is_file():
        raise FileNotFoundError(args.config)

    if not args.test_data.is_file():
        raise FileNotFoundError(args.test_data)

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive.")

    missing = []

    for model, strategy, feature in configurations:
        tag = run_tag(
            model,
            strategy,
            feature,
            args.seed,
        )

        run_dir = args.checkpoint_dir / tag
        checkpoint = run_dir / "best.pt"

        if not checkpoint.is_file():
            missing.append(checkpoint)

        if not args.skip_validation_curves:
            history = run_dir / "history.json"

            if not history.is_file():
                missing.append(history)

    if missing:
        paths = "\n".join(str(path) for path in missing)

        raise FileNotFoundError(
            f"Required experiment files are missing:\n{paths}"
        )


def validate_checkpoint_config(
    config,
    model,
    strategy,
    feature,
    seed,
):
    actual = (
        str(config["architecture"]).lower(),
        str(config["strategy"]).lower(),
        str(config.get("feature_config", "C")).upper(),
        int(config["seed"]),
    )

    expected = (
        model,
        strategy,
        feature,
        seed,
    )

    if actual != expected:
        raise ValueError(
            f"Checkpoint configuration mismatch: "
            f"expected {expected}, got {actual}"
        )


def validate_predictions(prediction, tag):
    positions = np.asarray(
        prediction["positions"]
    )

    targets = np.asarray(
        prediction["targets"]
    )

    history = np.asarray(
        prediction["hist_latlon"]
    )

    n_windows = len(
        prediction["sample_id"]
    )

    expected_shape = (
        n_windows,
        len(HORIZONS),
        2,
    )

    if positions.shape != expected_shape:
        raise ValueError(
            f"{tag}: invalid prediction shape "
            f"{positions.shape}"
        )

    if targets.shape != expected_shape:
        raise ValueError(
            f"{tag}: invalid target shape "
            f"{targets.shape}"
        )

    if history.shape != (n_windows, 6, 2):
        raise ValueError(
            f"{tag}: invalid historical position shape "
            f"{history.shape}"
        )

    for name, values in (
        ("positions", positions),
        ("targets", targets),
        ("history", history),
    ):
        if not np.isfinite(values).all():
            raise ValueError(
                f"{tag}: non-finite values in {name}"
            )


def validate_common_population(
    reference,
    prediction,
    reference_tag,
    current_tag,
):
    assert_consistent_samples(
        reference["sample_id"],
        prediction["sample_id"],
        reference_tag,
        current_tag,
    )

    for key in ("sid", "season"):
        np.testing.assert_array_equal(
            reference[key],
            prediction[key],
            err_msg=f"{current_tag}: inconsistent {key}",
        )

    for key in ("targets", "hist_latlon"):
        np.testing.assert_allclose(
            reference[key],
            prediction[key],
            rtol=0,
            atol=1e-8,
            err_msg=f"{current_tag}: inconsistent {key}",
        )


def validate_metrics(metrics, args, tag):
    if metrics["n_windows"] != args.expected_windows:
        raise ValueError(
            f"{tag}: expected {args.expected_windows} windows, "
            f"got {metrics['n_windows']}"
        )

    if metrics["n_storms"] != args.expected_storms:
        raise ValueError(
            f"{tag}: expected {args.expected_storms} storms, "
            f"got {metrics['n_storms']}"
        )

    mte = np.asarray(
        metrics["mte_full_km"],
        dtype=float,
    )

    errors = np.asarray(
        metrics["per_sample_errors_km"],
        dtype=float,
    )

    if mte.shape != (len(HORIZONS),):
        raise ValueError(
            f"{tag}: expected eight MTE values."
        )

    if errors.shape != (
        args.expected_windows,
        len(HORIZONS),
    ):
        raise ValueError(
            f"{tag}: invalid error matrix shape."
        )

    if not np.isfinite(errors).all():
        raise ValueError(
            f"{tag}: non-finite test errors."
        )

    if np.any(errors < 0):
        raise ValueError(
            f"{tag}: negative distance errors."
        )

    np.testing.assert_allclose(
        metrics["ade_km"],
        mte.mean(),
        rtol=1e-6,
        atol=1e-8,
    )

    np.testing.assert_allclose(
        metrics["fde_km"],
        mte[-1],
        rtol=1e-6,
        atol=1e-8,
    )

    np.testing.assert_allclose(
        metrics["mte_km"][48],
        metrics["fde_km"],
        rtol=1e-6,
        atol=1e-8,
    )


def evaluate_all(args, configurations, device):
    predictions = {}
    results = {}

    reference = None
    reference_tag = None

    # Re-run inference only, using the same test samples for all models.
    for index, key in enumerate(configurations, start=1):
        model, strategy, feature = key

        tag = run_tag(
            model,
            strategy,
            feature,
            args.seed,
        )

        checkpoint = (
            args.checkpoint_dir / tag / "best.pt"
        )

        print(
            f"[{index:02d}/{len(configurations)}] "
            f"Evaluating {tag}"
        )

        prediction = predict_split(
            checkpoint_path=str(checkpoint),
            npz_path=str(args.test_data),
            device=device,
            batch_size=args.batch_size,
        )

        validate_checkpoint_config(
            prediction["config"],
            model,
            strategy,
            feature,
            args.seed,
        )

        validate_predictions(
            prediction,
            tag,
        )

        if reference is None:
            reference = prediction
            reference_tag = tag
        else:
            validate_common_population(
                reference,
                prediction,
                reference_tag,
                tag,
            )

        metrics = evaluate_trajectories(
            predictions=prediction["positions"],
            targets=prediction["targets"],
            storm_ids=prediction["sid"],
            sample_ids=prediction["sample_id"],
        )

        validate_metrics(
            metrics,
            args,
            tag,
        )

        predictions[key] = prediction
        results[key] = metrics

        print(
            f"  ADE: {metrics['ade_km']:.2f} km | "
            f"FDE: {metrics['fde_km']:.2f} km"
        )

    return predictions, results


def load_histories(args, configurations):
    histories = {}

    for model, strategy, feature in configurations:
        tag = run_tag(
            model,
            strategy,
            feature,
            args.seed,
        )

        path = (
            args.checkpoint_dir / tag / "history.json"
        )

        with path.open(encoding="utf-8") as file:
            history = json.load(file)

        values = np.asarray(
            history["val_ade"],
            dtype=float,
        )

        if values.size == 0:
            raise ValueError(
                f"{tag}: empty validation history."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                f"{tag}: invalid validation history."
            )

        histories[
            (model, strategy, feature)
        ] = history

    return histories


def load_movement_labels(args, reference):
    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    movement_config = config.get(
        "movement_experiment",
        {},
    )

    labels, _ = classify_movement(
        reference["hist_latlon"],
        turn_deg=float(
            movement_config.get("turn_deg", 30.0)
        ),
        low_speed_kmh=float(
            movement_config.get("low_speed_kmh", 5.0)
        ),
    )

    return labels


def export_metrics(
    results,
    predictions,
    configurations,
    args,
):
    rows = []

    for key in configurations:
        model, strategy, feature = key

        metrics = results[key]
        prediction = predictions[key]

        row = {
            "model": model.upper(),
            "strategy": strategy,
            "feature": feature,
            "seed": args.seed,
            "run_tag": run_tag(
                model,
                strategy,
                feature,
                args.seed,
            ),
            "n_params": prediction.get("n_params"),
            "test_n_windows": metrics["n_windows"],
            "test_n_storms": metrics["n_storms"],
        }

        for horizon, value in zip(
            HORIZONS,
            metrics["mte_full_km"],
        ):
            row[f"test_mte_{horizon}h_km"] = value

        row["test_ade_km"] = metrics["ade_km"]
        row["test_fde_km"] = metrics["fde_km"]

        rows.append(row)

    frame = pd.DataFrame(rows)

    expected_count = (
        len(MODELS)
        * len(STRATEGIES)
        * len(FEATURES)
    )

    if len(frame) != expected_count:
        raise ValueError(
            f"Expected {expected_count} experiment rows."
        )

    if frame.duplicated(
        ["model", "strategy", "feature", "seed"]
    ).any():
        raise ValueError(
            "Duplicate experiment configurations."
        )

    output = (
        args.output_dir / "figure_source_metrics.csv"
    )

    frame.to_csv(
        output,
        index=False,
    )

    print(f"Saved: {output}")


def export_movement_metrics(
    results,
    movement_labels,
    reference,
    args,
):
    rows = []

    for key, metrics in results.items():
        model, strategy, feature = key

        errors = np.asarray(
            metrics["per_sample_errors_km"]
        )

        for group in np.unique(movement_labels):
            mask = movement_labels == group
            group_errors = errors[mask]

            row = {
                "model": model.upper(),
                "strategy": strategy,
                "feature": feature,
                "seed": args.seed,
                "movement_group": group,
                "n_windows": int(mask.sum()),
                "n_storms": int(
                    np.unique(
                        reference["sid"][mask]
                    ).size
                ),
            }

            for index, horizon in enumerate(HORIZONS):
                row[f"mte_{horizon}h_km"] = float(
                    group_errors[:, index].mean()
                )

            row["ade_km"] = float(
                group_errors.mean()
            )

            row["fde_km"] = float(
                group_errors[:, -1].mean()
            )

            rows.append(row)

    output = (
        args.output_dir / "figure_source_movement.csv"
    )

    pd.DataFrame(rows).to_csv(
        output,
        index=False,
    )

    print(f"Saved: {output}")


def main():
    args = parse_args()

    configurations = get_configurations()

    validate_inputs(
        args,
        configurations,
    )

    device = resolve_device(args.device)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    configure_style()

    print(f"Device: {device}")
    print(f"Seed: {args.seed}")
    print(f"Experiments: {len(configurations)}")
    print(f"Output: {args.output_dir}")

    predictions, results = evaluate_all(
        args,
        configurations,
        device,
    )

    reference = predictions[
        ("lstm", "direct", "A")
    ]

    movement_labels = load_movement_labels(
        args,
        reference,
    )

    export_metrics(
        results,
        predictions,
        configurations,
        args,
    )

    export_movement_metrics(
        results,
        movement_labels,
        reference,
        args,
    )

    plot_mte_by_horizon(
        results,
        args.output_dir,
    )

    plot_direct_vs_recursive(
        results,
        args.output_dir,
    )

    plot_feature_ablation(
        results,
        args.output_dir,
    )

    plot_strategy_gap(
        results,
        args.output_dir,
    )

    plot_movement_analysis(
        results,
        movement_labels,
        args.output_dir,
    )

    if not args.skip_validation_curves:
        histories = load_histories(
            args,
            configurations,
        )

        plot_validation_ade(
            histories,
            args.output_dir,
        )

    if not args.skip_trajectories:
        plot_trajectory_comparison(
            predictions,
            results,
            movement_labels,
            args.trajectory_feature,
            args.trajectory_strategy,
            args.output_dir,
        )

    print("\nReport figures generated successfully.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())