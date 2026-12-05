
import itertools
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "experiments/checkpoints"
RESULTS = ROOT / "experiments/results"
RESULTS.mkdir(parents=True, exist_ok=True)

MODELS = ["rnn", "gru", "lstm", "transformer"]
STRATEGIES = ["direct", "recursive"]
FEATURES = ["A", "B", "C"]
SEED = 0


def run(*args):
    subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        check=True,
    )


def main():
    rows = []

    for model, strategy, feature in itertools.product(
        MODELS, STRATEGIES, FEATURES
    ):
        tag = f"{model}_{strategy}_{feature}_s{SEED}"
        checkpoint = CHECKPOINTS / tag / "best.pt"
        output = RESULTS / f"{tag}_test.json"

        print(f"\n{'=' * 60}")
        print(f"Experiment: {tag}")
        print(f"{'=' * 60}")

        # Train only when checkpoint is missing.
        if not checkpoint.is_file():
            run(
                "scripts/train.py",
                "--model", model,
                "--strategy", strategy,
                "--feature", feature,
                "--seed", str(SEED),
            )
        else:
            print("Checkpoint exists. Skip training.")

        # Evaluate the selected checkpoint on test set.
        run(
            "scripts/evaluate.py",
            "--checkpoint", str(checkpoint),
            "--split", "test",
            "--out", str(output),
        )

        with output.open(encoding="utf-8") as f:
            metrics = json.load(f)

        mte = metrics["mte_km"]
        ade = metrics["ade_km"]
        fde = metrics["fde_km"]

        # Sanity checks.
        assert metrics["split"] == "test"
        assert metrics["n_windows"] == 2207
        assert metrics["n_storms"] == 98
        assert len(metrics["mte_full_km"]) == 8
        assert np.isclose(float(mte["48"]), fde)
        assert np.isclose(
            np.mean(metrics["mte_full_km"]), ade
        )

        rows.append({
            "model": model.upper(),
            "strategy": strategy,
            "feature": feature,
            "seed": SEED,
            "run_tag": tag,
            "test_mte_6h_km": mte["6"],
            "test_mte_12h_km": mte["12"],
            "test_mte_24h_km": mte["24"],
            "test_mte_48h_km": mte["48"],
            "test_ade_km": ade,
            "test_fde_km": fde,
            "test_n_windows": metrics["n_windows"],
            "test_n_storms": metrics["n_storms"],
            "n_params": metrics["n_params"],
        })

        # Save incremental progress.
        pd.DataFrame(rows).to_csv(
            RESULTS / "full_comparison.csv",
            index=False,
        )

    df = pd.DataFrame(rows)
    assert len(df) == 24
    assert not df.duplicated(
        ["model", "strategy", "feature", "seed"]
    ).any()

    print("\nFull comparison completed.")
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
