from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cartopy.crs as ccrs
import cartopy.feature as cfeature

from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator


MODELS = ("rnn", "gru", "lstm", "transformer")
STRATEGIES = ("direct", "recursive")
FEATURES = ("A", "B", "C")
HORIZONS = np.arange(6, 49, 6)

MODEL_LABELS = {
    "rnn": "RNN",
    "gru": "GRU",
    "lstm": "LSTM",
    "transformer": "Transformer",
}

MODEL_COLORS = {
    "rnn": "#0072B2",
    "gru": "#E69F00",
    "lstm": "#009E73",
    "transformer": "#CC79A7",
}

MODEL_MARKERS = {
    "rnn": "o",
    "gru": "s",
    "lstm": "^",
    "transformer": "D",
}

STRATEGY_STYLES = {
    "direct": "-",
    "recursive": "--",
}

STRATEGY_COLORS = {
    "direct": "#0072B2",
    "recursive": "#D55E00",
}

FEATURE_LABELS = {
    "A": "Position only",
    "B": "Position + speed/direction",
    "C": "Position + velocity components",
}


def configure_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "legend.frameon": False,
        "grid.color": "#D0D0D0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_figure(fig, output_dir, filename):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for extension in ("pdf", "png"):
        path = output_dir / f"{filename}.{extension}"
        fig.savefig(path, dpi=300)
        print(f"Saved: {path}")

    plt.close(fig)


def model_strategy_handles():
    return [
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
            linestyle=STRATEGY_STYLES[strategy],
            linewidth=1.8,
            markersize=4,
            label=f"{MODEL_LABELS[model]} ({strategy.capitalize()})",
        )
        for model in MODELS
        for strategy in STRATEGIES
    ]


def plot_mte_by_horizon(results, output_dir):
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13.5, 4.8),
        sharex=True,
        sharey=True,
    )

    for index, (ax, feature) in enumerate(zip(axes, FEATURES)):
        for model in MODELS:
            for strategy in STRATEGIES:
                metrics = results[(model, strategy, feature)]

                ax.plot(
                    HORIZONS,
                    metrics["mte_full_km"],
                    color=MODEL_COLORS[model],
                    linestyle=STRATEGY_STYLES[strategy],
                    marker=MODEL_MARKERS[model],
                    markersize=4,
                    linewidth=1.7,
                )

        ax.set_title(
            f"({chr(97 + index)}) Setting {feature}\n"
            f"{FEATURE_LABELS[feature]}"
        )
        ax.set_xlabel("Forecast horizon (h)")
        ax.set_xticks(HORIZONS)
        ax.set_xlim(4, 50)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y")

    axes[0].set_ylabel("Mean Track Error (km)")

    fig.legend(
        handles=model_strategy_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        columnspacing=1.5,
        handlelength=2.8,
    )

    fig.subplots_adjust(
        top=0.77,
        bottom=0.13,
        left=0.07,
        right=0.98,
        wspace=0.12,
    )

    save_figure(fig, output_dir, "mte_by_horizon")


def plot_direct_vs_recursive(results, output_dir):
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(11, 10),
        sharex=True,
        sharey="col",
    )

    metrics = (
        ("ade_km", "ADE (km)"),
        ("fde_km", "FDE at +48h (km)"),
    )

    x = np.arange(len(MODELS))
    width = 0.34

    for row, feature in enumerate(FEATURES):
        for column, (metric_key, metric_label) in enumerate(metrics):
            ax = axes[row, column]

            for index, strategy in enumerate(STRATEGIES):
                values = [
                    results[(model, strategy, feature)][metric_key]
                    for model in MODELS
                ]

                offset = (index - 0.5) * width

                bars = ax.bar(
                    x + offset,
                    values,
                    width=width,
                    color=STRATEGY_COLORS[strategy],
                    edgecolor="white",
                    linewidth=0.5,
                    label=strategy.capitalize(),
                )

                ax.bar_label(
                    bars,
                    labels=[f"{value:.1f}" for value in values],
                    padding=3,
                    fontsize=8,
                    rotation=90,
                )

            panel = chr(97 + row * 2 + column)

            ax.set_title(
                f"({panel}) Setting {feature} — {metric_label}"
            )
            ax.set_xticks(
                x,
                [MODEL_LABELS[model] for model in MODELS],
            )
            ax.set_ylabel(metric_label)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y")

            if row == len(FEATURES) - 1:
                ax.set_xlabel("Model architecture")

    for column, (metric_key, _) in enumerate(metrics):
        maximum = max(
            result[metric_key]
            for result in results.values()
        )

        for ax in axes[:, column]:
            ax.set_ylim(0, maximum * 1.24)

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.95))

    save_figure(fig, output_dir, "direct_vs_recursive")


def plot_feature_ablation(results, output_dir):
    configurations = [
        (model, strategy)
        for model in MODELS
        for strategy in STRATEGIES
    ]

    values = np.array([
        [
            results[(model, strategy, feature)]["ade_km"]
            for feature in FEATURES
        ]
        for model, strategy in configurations
    ])

    improvements = (
        (values[:, [0]] - values[:, 1:])
        / values[:, [0]]
        * 100
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 6),
        gridspec_kw={"width_ratios": [1.2, 1]},
    )

    ax_ade, ax_improvement = axes

    ade_image = ax_ade.imshow(
        values,
        cmap="YlGnBu_r",
        aspect="auto",
    )

    improvement_limit = max(
        float(np.abs(improvements).max()),
        1.0,
    )

    improvement_image = ax_improvement.imshow(
        improvements,
        cmap="RdBu",
        vmin=-improvement_limit,
        vmax=improvement_limit,
        aspect="auto",
    )

    for row in range(values.shape[0]):
        best_value = values[row].min()

        for column in range(values.shape[1]):
            value = values[row, column]
            normalized = ade_image.norm(value)

            ax_ade.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if normalized < 0.45 else "black",
                fontweight=(
                    "bold"
                    if np.isclose(
                        value,
                        best_value,
                        rtol=0,
                        atol=1e-9,
                    )
                    else "normal"
                ),
                fontsize=10,
            )

    for row in range(improvements.shape[0]):
        for column in range(improvements.shape[1]):
            value = improvements[row, column]

            ax_improvement.text(
                column,
                row,
                f"{value:+.2f}%",
                ha="center",
                va="center",
                color=(
                    "white"
                    if abs(value) > improvement_limit * 0.65
                    else "black"
                ),
                fontsize=10,
            )

    row_labels = [
        f"{MODEL_LABELS[model]} / {strategy.capitalize()}"
        for model, strategy in configurations
    ]

    ax_ade.set_xticks(
        np.arange(len(FEATURES)),
        [f"Setting {feature}" for feature in FEATURES],
    )

    ax_improvement.set_xticks(
        np.arange(2),
        ["B vs. A", "C vs. A"],
    )

    ax_ade.set_yticks(
        np.arange(len(configurations)),
        row_labels,
    )

    ax_improvement.set_yticks(
        np.arange(len(configurations)),
        [],
    )

    ax_ade.set_title("(a) Absolute test ADE")
    ax_improvement.set_title("(b) Relative ADE improvement")

    for ax in axes:
        ax.tick_params(length=0)
        ax.set_yticks(
            np.arange(-0.5, len(configurations), 1),
            minor=True,
        )
        ax.set_xticks(
            np.arange(-0.5, len(ax.get_xticks()), 1),
            minor=True,
        )
        ax.grid(
            which="minor",
            color="white",
            linestyle="-",
            linewidth=1.5,
        )
        ax.tick_params(which="minor", length=0)

        for spine in ax.spines.values():
            spine.set_visible(False)

    colorbar_ade = fig.colorbar(
        ade_image,
        ax=ax_ade,
        fraction=0.046,
        pad=0.04,
    )
    colorbar_ade.set_label("ADE (km)")

    colorbar_improvement = fig.colorbar(
        improvement_image,
        ax=ax_improvement,
        fraction=0.046,
        pad=0.04,
    )
    colorbar_improvement.set_label("Improvement (%)")

    fig.tight_layout()

    save_figure(fig, output_dir, "feature_ablation_heatmap")


def plot_strategy_gap(results, output_dir):
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 4.2),
        sharex=True,
        sharey=True,
    )

    for index, (ax, feature) in enumerate(zip(axes, FEATURES)):
        for model in MODELS:
            direct = np.asarray(
                results[(model, "direct", feature)]["mte_full_km"]
            )

            recursive = np.asarray(
                results[(model, "recursive", feature)]["mte_full_km"]
            )

            gap = recursive - direct

            ax.plot(
                HORIZONS,
                gap,
                color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model],
                markersize=4,
                linewidth=1.8,
                label=MODEL_LABELS[model],
            )

        ax.axhline(
            0,
            color="#333333",
            linestyle="--",
            linewidth=1,
        )

        ax.set_title(
            f"({chr(97 + index)}) Setting {feature}"
        )
        ax.set_xlabel("Forecast horizon (h)")
        ax.set_xticks(HORIZONS)
        ax.set_xlim(4, 50)
        ax.grid(axis="y")

    axes[0].set_ylabel(
        "MTE difference (km)\nRecursive − Direct"
    )

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
    )

    fig.subplots_adjust(
        top=0.82,
        bottom=0.16,
        left=0.08,
        right=0.98,
        wspace=0.12,
    )

    save_figure(fig, output_dir, "forecasting_strategy_gap")


def plot_validation_ade(histories, output_dir):
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(11, 9),
        sharex=True,
        sharey=True,
    )

    for row, feature in enumerate(FEATURES):
        for column, strategy in enumerate(STRATEGIES):
            ax = axes[row, column]

            for model in MODELS:
                history = histories[(model, strategy, feature)]

                values = np.asarray(
                    history["val_ade"],
                    dtype=float,
                )

                epochs = np.arange(1, len(values) + 1)
                best_index = np.argmin(values)

                ax.plot(
                    epochs,
                    values,
                    color=MODEL_COLORS[model],
                    linewidth=1.5,
                    alpha=0.9,
                    label=MODEL_LABELS[model],
                )

                ax.scatter(
                    epochs[best_index],
                    values[best_index],
                    color=MODEL_COLORS[model],
                    marker=MODEL_MARKERS[model],
                    s=30,
                    edgecolor="white",
                    linewidth=0.6,
                    zorder=5,
                )

            panel = chr(97 + row * 2 + column)

            ax.set_title(
                f"({panel}) Setting {feature} — "
                f"{strategy.capitalize()}"
            )
            ax.xaxis.set_major_locator(MultipleLocator(20))
            ax.grid(axis="y")

            if column == 0:
                ax.set_ylabel("Validation ADE (km)")

            if row == len(FEATURES) - 1:
                ax.set_xlabel("Epoch")

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.95))

    save_figure(fig, output_dir, "validation_ade")


def plot_movement_analysis(results, movement_labels, output_dir):
    groups = (
        ("straight", "Straight-moving"),
        ("turning", "Turning"),
        ("ambiguous", "Slow-moving / ambiguous"),
    )

    configurations = [
        (model, strategy)
        for model in MODELS
        for strategy in STRATEGIES
    ]

    active_groups = [
        (group, label)
        for group, label in groups
        if np.any(movement_labels == group)
    ]

    if not active_groups:
        raise ValueError("No movement groups available.")

    matrices = []

    for feature in FEATURES:
        values = np.array([
            [
                results[
                    (model, strategy, feature)
                ]["per_sample_errors_km"][
                    movement_labels == group
                ].mean()
                for group, _ in active_groups
            ]
            for model, strategy in configurations
        ])

        matrices.append(values)

    minimum = min(matrix.min() for matrix in matrices)
    maximum = max(matrix.max() for matrix in matrices)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 5.5),
        sharey=True,
        layout="constrained",
    )

    for index, (ax, feature, values) in enumerate(
        zip(axes, FEATURES, matrices)
    ):
        image = ax.imshow(
            values,
            cmap="YlGnBu_r",
            aspect="auto",
            vmin=minimum,
            vmax=maximum,
        )

        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                value = values[row, column]

                ax.text(
                    column,
                    row,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=(
                        "white"
                        if image.norm(value) < 0.45
                        else "black"
                    ),
                )

        column_labels = [
            f"{label}\n"
            f"(n={np.sum(movement_labels == group):,})"
            for group, label in active_groups
        ]

        ax.set_xticks(
            np.arange(len(active_groups)),
            column_labels,
            rotation=25,
            ha="right",
        )

        ax.set_title(
            f"({chr(97 + index)}) Setting {feature}"
        )

        ax.tick_params(length=0)

    axes[0].set_yticks(
        np.arange(len(configurations)),
        [
            f"{MODEL_LABELS[model]} / {strategy.capitalize()}"
            for model, strategy in configurations
        ],
    )

    colorbar = fig.colorbar(
        image,
        ax=axes,
        shrink=0.85,
        pad=0.02,
    )

    colorbar.set_label("Test ADE (km)")

    save_figure(fig, output_dir, "movement_analysis")


def select_trajectory_cases(
    movement_labels,
    reference_errors,
    storm_ids,
):
    cases = {}
    used_storms = set()

    for group, title in (
        ("straight", "Straight-moving"),
        ("turning", "Turning"),
        ("ambiguous", "Slow-moving"),
    ):
        candidates = np.flatnonzero(movement_labels == group)

        if candidates.size == 0:
            continue

        median_error = np.median(
            reference_errors[candidates]
        )

        ordered = candidates[
            np.argsort(
                np.abs(
                    reference_errors[candidates] - median_error
                ),
                kind="stable",
            )
        ]

        selected = next(
            (
                int(index)
                for index in ordered
                if storm_ids[index] not in used_storms
            ),
            None,
        )

        if selected is not None:
            cases[title] = selected
            used_storms.add(storm_ids[selected])

    difficult_cases = np.argsort(
        -reference_errors,
        kind="stable",
    )

    selected = next(
        (
            int(index)
            for index in difficult_cases
            if storm_ids[index] not in used_storms
        ),
        None,
    )

    if selected is not None:
        cases["High-error case"] = selected

    return cases


def relative_longitudes(longitudes, center):
    return (
        np.asarray(longitudes, dtype=float)
        - center
        + 180
    ) % 360 - 180


def plot_track(
    ax,
    track,
    center_longitude,
    projection,
    **kwargs,
):
    track = np.asarray(track)

    return ax.plot(
        relative_longitudes(
            track[:, 1],
            center_longitude,
        ),
        track[:, 0],
        transform=projection,
        **kwargs,
    )


def plot_trajectory_comparison(
    predictions,
    results,
    movement_labels,
    feature,
    strategy,
    output_dir,
):
    # Select cases using the fixed phase-1 baseline.
    reference_key = ("lstm", "direct", "A")
    reference = predictions[reference_key]

    reference_errors = results[
        reference_key
    ]["per_trajectory_ade_km"]

    storm_ids = np.asarray(
        reference["sid"],
        dtype=str,
    )

    cases = select_trajectory_cases(
        movement_labels,
        reference_errors,
        storm_ids,
    )

    if not cases:
        raise ValueError("No trajectory cases available.")

    fig = plt.figure(figsize=(11, 9))
    records = []

    for panel, (case_name, index) in enumerate(cases.items()):
        history = reference["hist_latlon"][index, -5:]
        target = reference["targets"][index]
        origin = history[-1]

        observed_future = np.vstack([
            origin,
            target,
        ])

        tracks = {
            model: np.vstack([
                origin,
                predictions[
                    (model, strategy, feature)
                ]["positions"][index],
            ])
            for model in MODELS
        }

        center_longitude = (
            float(origin[1]) + 180
        ) % 360 - 180

        projection = ccrs.PlateCarree(
            central_longitude=center_longitude
        )

        ax = fig.add_subplot(
            2,
            2,
            panel + 1,
            projection=projection,
        )

        all_positions = np.vstack([
            history,
            observed_future,
            *tracks.values(),
        ])

        latitudes = all_positions[:, 0]

        longitudes = relative_longitudes(
            all_positions[:, 1],
            center_longitude,
        )

        lon_padding = max(
            np.ptp(longitudes) * 0.15,
            1.0,
        )

        lat_padding = max(
            np.ptp(latitudes) * 0.15,
            1.0,
        )

        ax.set_extent(
            [
                max(-179.9, longitudes.min() - lon_padding),
                min(179.9, longitudes.max() + lon_padding),
                max(-89.9, latitudes.min() - lat_padding),
                min(89.9, latitudes.max() + lat_padding),
            ],
            crs=projection,
        )

        ax.add_feature(
            cfeature.OCEAN.with_scale("110m"),
            facecolor="#F5F9FC",
        )

        ax.add_feature(
            cfeature.LAND.with_scale("110m"),
            facecolor="#E8E8E8",
        )

        ax.coastlines(
            resolution="110m",
            linewidth=0.6,
            color="#777777",
        )

        gridlines = ax.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=True,
            linewidth=0.5,
            linestyle="--",
            color="#999999",
            alpha=0.5,
        )

        gridlines.top_labels = False
        gridlines.right_labels = False
        gridlines.xlabel_style = {"size": 9}
        gridlines.ylabel_style = {"size": 9}

        plot_track(
            ax,
            history,
            center_longitude,
            projection,
            color="#777777",
            linestyle="-",
            marker="o",
            markersize=3.5,
            linewidth=2,
            zorder=4,
        )

        plot_track(
            ax,
            observed_future,
            center_longitude,
            projection,
            color="black",
            linestyle="-",
            marker="o",
            markersize=4,
            linewidth=2.2,
            zorder=6,
        )

        for model, track in tracks.items():
            plot_track(
                ax,
                track,
                center_longitude,
                projection,
                color=MODEL_COLORS[model],
                linestyle="--",
                marker=MODEL_MARKERS[model],
                markersize=3.5,
                linewidth=1.6,
                zorder=5,
            )

        ax.scatter(
            0,
            origin[0],
            transform=projection,
            marker="*",
            color="black",
            s=100,
            edgecolor="white",
            linewidth=0.7,
            zorder=8,
        )

        for step in (2, 4, 8):
            point = target[step - 1]

            longitude = relative_longitudes(
                point[1],
                center_longitude,
            )

            ax.annotate(
                f"+{step * 6}h",
                xy=(longitude, point[0]),
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=8,
                color="black",
                zorder=9,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.75,
                    "pad": 1,
                },
            )

        ax.set_title(
            f"({chr(97 + panel)}) {case_name}\n"
            f"SID: {storm_ids[index]}",
            fontsize=11,
        )

        record = {
            "case": case_name,
            "storm_id": storm_ids[index],
            "sample_id": str(
                reference["sample_id"][index]
            ),
            "season": int(
                reference["season"][index]
            ),
            "feature": feature,
            "strategy": strategy,
            "reference_ade_km": reference_errors[index],
        }

        for model in MODELS:
            metrics = results[
                (model, strategy, feature)
            ]

            record[f"{model}_ade_km"] = metrics[
                "per_trajectory_ade_km"
            ][index]

            record[f"{model}_fde_km"] = metrics[
                "per_sample_errors_km"
            ][index, -1]

        records.append(record)

    handles = [
        Line2D(
            [0],
            [0],
            color="#777777",
            marker="o",
            linewidth=2,
            label="Observed history",
        ),
        Line2D(
            [0],
            [0],
            color="black",
            marker="o",
            linewidth=2,
            label="Ground truth",
        ),
        Line2D(
            [0],
            [0],
            color="black",
            marker="*",
            linestyle="None",
            markersize=9,
            label="Forecast origin",
        ),
    ]

    handles.extend([
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
            linestyle="--",
            linewidth=1.6,
            label=MODEL_LABELS[model],
        )
        for model in MODELS
    ])

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
        columnspacing=1.5,
    )

    fig.subplots_adjust(
        top=0.85,
        bottom=0.05,
        left=0.06,
        right=0.97,
        wspace=0.25,
        hspace=0.35,
    )

    filename = (
        f"trajectory_comparison_{feature}_{strategy}"
    )

    save_figure(
        fig,
        output_dir,
        filename,
    )

    pd.DataFrame(records).to_csv(
        Path(output_dir) / f"{filename}_cases.csv",
        index=False,
    )