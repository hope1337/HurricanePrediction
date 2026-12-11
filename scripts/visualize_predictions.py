"""Visualise trained checkpoints on real IBTrACS tracks (decoded lat/lon).

Draws, for a chosen forecast window, the observed history, the ground-truth
future track and the predictions of one or more checkpoints, plus each
model's Haversine error per lead time.  Also prints overall ADE/FDE so the
best checkpoint on the split is immediately visible.

Examples
--------
# 3 worst forecast windows, all six main checkpoints overlaid
python scripts/visualize_predictions.py --rank worst --top 3

# a single window by index (row in the split .npz) with two models
python scripts/visualize_predictions.py --index 42 \
    --checkpoint experiments/checkpoints/rnn_recursive_C_s0/best.pt \
    --checkpoint experiments/checkpoints/rnn_direct_C_s0/best.pt

# every window of one storm, ranked best -> worst
python scripts/visualize_predictions.py --storm-id 2021046N06142 --rank best --top 2

Outputs: ``experiments/figures/tracks/*.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.evaluator import assert_consistent_samples  # noqa: E402
from src.evaluation.metrics import (HORIZON_HOURS, ade, fde,  # noqa: E402
                                    pairwise_errors_km,
                                    per_trajectory_ade)
from src.training.inference import predict_split  # noqa: E402

CKPT_DIR = ROOT / "experiments/checkpoints"
PLOT_KEYS = ["rnn_recursive_C_s0", "rnn_direct_C_s0", "gru_recursive_C_s0",
             "gru_direct_C_s0", "lstm_recursive_C_s0", "lstm_direct_C_s0"]
COLORS = {"rnn_recursive_C_s0": "#1f77b4", "rnn_direct_C_s0": "#17becf",
          "gru_recursive_C_s0": "#2ca02c", "gru_direct_C_s0": "#98df8a",
          "lstm_recursive_C_s0": "#d62728", "lstm_direct_C_s0": "#ff7f0e"}

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 9})


def _tag(checkpoint: Path) -> str:
    return checkpoint.resolve().parent.name


def _color(tag: str, i: int) -> str:
    if tag in COLORS:
        return COLORS[tag]
    return plt.get_cmap("tab10")(i % 10)


def _continuous(lon, ref_deg: float) -> np.ndarray:
    """Unwrap a lon series and shift it nearest to ``ref_deg`` (plot continuity)."""
    lon = np.deg2rad(np.asarray(lon, dtype=float))
    ref = np.deg2rad(ref_deg)
    out = np.rad2deg(np.unwrap(np.concatenate([[ref], lon])))[1:]
    return out


def load_models(checkpoints: list[Path], npz: str, device: str) -> dict:
    """Run ``predict_split`` for every checkpoint and check shared samples."""
    preds = {}
    for ck in checkpoints:
        tag = _tag(ck)
        print(f"[load] {tag}")
        preds[tag] = predict_split(str(ck), npz, device=device)
    ref = next(iter(preds.values()))
    for tag, p in preds.items():
        assert_consistent_samples(ref["sample_id"], p["sample_id"],
                                  "reference", tag)
    return preds


def print_overall(preds: dict) -> None:
    """Overall ADE/FDE on the split -> which checkpoint is best."""
    print(f"\n{'checkpoint':24s} {'ADE km':>9s} {'FDE km':>9s} {'+6h':>7s} "
          f"{'+24h':>8s} {'+48h':>8s}")
    rows = []
    for tag, p in preds.items():
        err = pairwise_errors_km(p["positions"], p["targets"])
        a, _ = ade(err)
        f, _ = fde(err)
        mte = err.mean(axis=0)
        rows.append((a, tag))
        print(f"{tag:24s} {a:9.1f} {f:9.1f} {mte[0]:7.1f} {mte[3]:8.1f} {mte[7]:8.1f}")
    best = min(rows)[1]
    print(f"-> best by ADE on this split: {best}")


def select_indices(preds: dict, args) -> list[int]:
    ids = next(iter(preds.values()))["sample_id"]
    sids = next(iter(preds.values()))["sid"]
    candidates = np.arange(len(ids))
    if args.storm_id:
        mask = sids == args.storm_id
        if not mask.any():
            raise SystemExit(f"storm_id {args.storm_id!r} not found in split")
        candidates = candidates[mask]
    if args.sample_id:
        hits = np.where(ids == args.sample_id)[0]
        if len(hits) == 0:
            raise SystemExit(f"sample_id {args.sample_id!r} not found in split")
        return [int(hits[0])]
    if args.index is not None:
        if args.index not in candidates:
            raise SystemExit(f"index {args.index} not in the selected population")
        return [int(args.index)]
    # rank by mean ADE across the loaded models (dense: every model seen)
    mean_ade = np.mean([per_trajectory_ade(
        pairwise_errors_km(p["positions"], p["targets"])) for p in preds.values()],
        axis=0)
    order = candidates[np.argsort(mean_ade[candidates])]
    if args.rank == "worst":
        order = order[::-1]
    return [int(i) for i in order[:args.top]]


def plot_case(idx: int, preds: dict, out_path: Path, note: str) -> None:
    tags = list(preds)
    ref = preds[tags[0]]
    hist = np.asarray(ref["hist_latlon"][idx], float)   # [6,2] (lat, lon 0-360)
    truth = np.asarray(ref["targets"][idx], float)      # [8,2]
    sid = str(ref["sid"][idx])
    sample = str(ref["sample_id"][idx])
    init = sample.split("__")[1] if "__" in sample else "?"

    fig, (axm, axe) = plt.subplots(1, 2, figsize=(14.5, 6.4),
                                   gridspec_kw={"width_ratios": [1.3, 1]})

    # --- map panel -------------------------------------------------------
    lon_ref = float(hist[-1, 1])
    h_lon = _continuous(hist[:, 1], lon_ref)
    t_lon = _continuous(truth[:, 1], lon_ref)
    axm.plot(h_lon, hist[:, 0], "-o", color="0.45", lw=1.6, ms=4,
             label="observed history (t-30h..t)")
    axm.plot(np.r_[h_lon[-1], t_lon], np.r_[hist[-1, 0], truth[:, 0]],
             "--s", color="black", lw=1.8, ms=5, label="ground truth (+6h..+48h)")
    axm.plot(h_lon[-1], hist[-1, 0], "*", color="black", ms=16, zorder=5,
             label="forecast origin (t)")

    all_lat = list(hist[:, 0]) + list(truth[:, 0])
    all_lon = list(h_lon) + list(t_lon)
    for i, tag in enumerate(tags):
        p = np.asarray(preds[tag]["positions"][idx], float)
        p_lon = _continuous(p[:, 1], lon_ref)
        e = pairwise_errors_km(p[None], truth[None])[0]
        a, _ = ade(e[None])
        color = _color(tag, i)
        axm.plot(np.r_[h_lon[-1], p_lon], np.r_[hist[-1, 0], p[:, 0]], "-o",
                 color=color, lw=2.0, ms=4.5, alpha=0.95,
                 label=f"{tag}  ADE={a:.0f} km")
        all_lat += list(p[:, 0])
        all_lon += list(p_lon)
        axe.plot(HORIZON_HOURS, e, "-o", color=color, lw=1.8, ms=4,
                 label=f"{tag} FDE={e[-1]:.0f} km")

    pad = 0.6
    axm.set_xlim(min(all_lon) - pad, max(all_lon) + pad)
    axm.set_ylim(min(all_lat) - pad, max(all_lat) + pad)
    axm.set_aspect(1.0 / max(np.cos(np.deg2rad(np.mean(all_lat))), 0.2))
    axm.set_xlabel("longitude (°E)")
    axm.set_ylabel("latitude (°N)")
    axm.set_title(f"storm {sid} — init {init}\n{note}", fontsize=10)
    axm.legend(fontsize=7.5, loc="best", framealpha=0.9)

    # --- error panel -----------------------------------------------------
    axe.set_xlabel("lead time (hours)")
    axe.set_ylabel("Haversine error (km)")
    axe.set_xticks(HORIZON_HOURS)
    axe.set_title("error vs lead time (this window)", fontsize=10)
    axe.legend(fontsize=7.5, loc="upper left", framealpha=0.9)

    fig.suptitle(f"window index {idx} · {sample}", fontsize=9, y=1.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[saved] {out_path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Visualise model forecasts on real tracks.")
    ap.add_argument("--checkpoint", action="append", default=None,
                    help="checkpoint .pt; repeat for several models "
                         "(default: all six main C baselines)")
    ap.add_argument("--split", default="test",
                    choices=["train", "validation", "test"])
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--index", type=int, default=None,
                    help="row index in the split .npz")
    ap.add_argument("--sample-id", default=None)
    ap.add_argument("--storm-id", default=None)
    ap.add_argument("--rank", default="worst", choices=["best", "worst"],
                    help="ranking used when neither --index nor --sample-id given")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--outdir", default=str(ROOT / "experiments/figures/tracks"))
    ap.add_argument("--no-plot", action="store_true",
                    help="only print the overall metric table")
    args = ap.parse_args(argv)

    if args.checkpoint:
        checkpoints = [Path(c) for c in args.checkpoint]
    else:
        checkpoints = [CKPT_DIR / t / "best.pt" for t in PLOT_KEYS]
    checkpoints = [c for c in checkpoints if c.exists()]
    if not checkpoints:
        raise SystemExit("no checkpoint found")

    npz = str(Path(args.processed_dir) / f"{args.split}.npz")
    preds = load_models(checkpoints, npz, args.device)
    print_overall(preds)
    if args.no_plot:
        return 0

    outdir = Path(args.outdir)
    for idx in select_indices(preds, args):
        sid = str(next(iter(preds.values()))["sid"][idx])
        a = np.mean([ade(pairwise_errors_km(p["positions"][idx][None],
                                            p["targets"][idx][None]))[0]
                     for p in preds.values()])
        note = f"{args.rank} window · mean ADE over models {a:.0f} km"
        plot_case(idx, preds, outdir / f"{args.split}_{sid}_idx{idx:05d}_{args.rank}.png",
                  note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
