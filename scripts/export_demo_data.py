"""Export demo data for the offline hurricane-track visualisation.

Reads the test split (2021-2024), runs inference with the 7 config-C
checkpoints, joins raw IBTrACS intensity (USA_WIND / USA_PRES) for the
observed tracks, and writes ``demo/data/storms.json``.

Run:
    python scripts/export_demo_data.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.inference import predict_split  # noqa: E402
from src.evaluation.metrics import (HORIZON_HOURS, ade, fde,  # noqa: E402
                                    mte_by_horizon, pairwise_errors_km)

# --- configuration ---------------------------------------------------------

CHECKPOINTS = [
    "rnn_recursive_C_s0", "rnn_direct_C_s0",
    "gru_recursive_C_s0", "gru_direct_C_s0",
    "lstm_recursive_C_s0", "lstm_direct_C_s0",
    "transformer_direct_C_s0",
]

MODEL_LABELS = {
    "rnn_recursive_C_s0": ("RNN", "recursive"),
    "rnn_direct_C_s0": ("RNN", "direct"),
    "gru_recursive_C_s0": ("GRU", "recursive"),
    "gru_direct_C_s0": ("GRU", "direct"),
    "lstm_recursive_C_s0": ("LSTM", "recursive"),
    "lstm_direct_C_s0": ("LSTM", "direct"),
    "transformer_direct_C_s0": ("Transformer", "direct"),
}

# 6 storms: 2 super typhoons with recurve, 3 near/over Vietnam, 1 crossing
# Philippines -> South China Sea. Wind coverage and path diversity checked.
STORM_IDS = [
    "2021102N06144",  # SURIGAE (2021) - Cat5, long recurve
    "2023138N05151",  # MAWAR   (2023) - Cat5, recurve
    "2024244N09137",  # YAGI    (2024) - Cat5, northern Vietnam landfall
    "2022264N17132",  # NORU    (2022) - central Vietnam landfall
    "2021248N11131",  # CONSON  (2021) - TS, central Vietnam
    "2021346N05145",  # RAI     (2021) - Cat5, Philippines -> South China Sea
]

RAW_NC = ROOT / "data" / "IBTrACS.WP.v04r01.nc"
PROCESSED_DIR = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "experiments" / "checkpoints"
OUT_PATH = ROOT / "demo" / "public" / "data" / "storms.json"

FILL = -9999
TIME_EPOCH = datetime(1858, 11, 17, tzinfo=timezone.utc)


# --- raw IBTrACS access (h5py; netCDF4/xarray not required) ----------------

def _decode_bytes(arr: np.ndarray) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype.kind != "S":
        return raw
    flat = raw.reshape(-1, raw.shape[-1])
    out = np.empty(flat.shape[0], dtype=object)
    for i, row in enumerate(flat):
        out[i] = b"".join(row).decode("utf-8", errors="ignore").replace("\x00", "").strip()
    return out.reshape(raw.shape[:-1])


def read_raw_tracks(path: Path) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """Return ``(tracks, names)``: ``{sid: [{time,lat,lon,wind,pressure},...]}``
    (WP basin only) and ``{sid: name}``."""
    f = h5py.File(str(path), "r")
    try:
        sid = _decode_bytes(f["sid"][:])
        name = _decode_bytes(f["name"][:])
        numobs = f["numobs"][:].astype(int)
        iso = _decode_bytes(f["iso_time"][:])
        basin = _decode_bytes(f["basin"][:])
        lat = f["lat"][:].astype(float)
        lon = f["lon"][:].astype(float)
        wwind = f["usa_wind"][:].astype(float)
        wpres = f["usa_pres"][:].astype(float)
        n_storm = len(sid)
        tracks: dict[str, list[dict]] = {}
        names: dict[str, str] = {}
        for i in range(n_storm):
            n = min(max(numobs[i], 0), f["iso_time"].shape[1])
            if n <= 0:
                continue
            rows = []
            for j in range(n):
                if basin[i, j] != "WP":
                    continue
                la, lo = lat[i, j], lon[i, j]
                if not (np.isfinite(la) and np.isfinite(lo)):
                    continue
                w = wwind[i, j]
                p = wpres[i, j]
                rows.append({
                    "time": iso[i, j].replace(" ", "T") + "Z",
                    "lat": float(la),
                    "lon": float(lo) - 360.0 if lo > 180.0 else float(lo),
                    "wind": None if w == FILL or not np.isfinite(w) else int(w),
                    "pressure": None if p == FILL or not np.isfinite(p) else int(p),
                })
            if rows:
                # keep original time order (numobs is chronological)
                tracks[str(sid[i])] = rows
                names[str(sid[i])] = str(name[i])
        return tracks, names
    finally:
        f.close()


def _iso_ns(ns: int) -> str:
    """int64 nanosecond epoch -> ISO 8601 UTC string."""
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Export demo data to demo/data/storms.json")
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args(argv)

    npz_path = str(PROCESSED_DIR / "test.npz")

    # 1. Run inference for every checkpoint on the full test split.
    preds = {}
    for tag in CHECKPOINTS:
        ck = CKPT_DIR / tag / "best.pt"
        if not ck.exists():
            raise SystemExit(f"missing checkpoint: {ck}")
        print(f"[infer] {tag}")
        preds[tag] = predict_split(str(ck), npz_path, device=args.device,
                                   batch_size=args.batch_size)

    ref = next(iter(preds.values()))
    sid = ref["sid"]
    sample_id = ref["sample_id"]
    season = ref["season"]
    npz = np.load(npz_path, allow_pickle=False)
    t0_ns = npz["t0_ns"]
    target_ns = npz["target_ns"]

    # 2. Raw observed tracks (full lifecycle + intensity).
    print("[raw] loading IBTrACS tracks")
    tracks, names = read_raw_tracks(RAW_NC)

    # 3. Global per-lead-time error statistics (cone + chart), full test split.
    error_by_lead: dict[str, dict] = {}
    for tag, p in preds.items():
        err = pairwise_errors_km(p["positions"], p["targets"])  # [N,8]
        error_by_lead[tag] = {
            "mean": [float(x) for x in np.nanmean(err, axis=0)],
            "median": [float(x) for x in np.median(err, axis=0)],
            "p90": [float(x) for x in np.percentile(err, 90, axis=0)],
        }

    # 4. Model comparison table (ADE / FDE / MTE 6h/24h/48h).
    model_table = []
    for tag, p in preds.items():
        err = pairwise_errors_km(p["positions"], p["targets"])
        a, _ = ade(err)
        f, _ = fde(err)
        mte, _ = mte_by_horizon(err)  # [8]
        arch, strat = MODEL_LABELS[tag]
        model_table.append({
            "id": tag,
            "architecture": arch,
            "strategy": strat,
            "label": f"{arch} · {strat}",
            "ade": round(a, 1), "fde": round(f, 1),
            "mte_6h": round(float(mte[0]), 1),
            "mte_24h": round(float(mte[3]), 1),
            "mte_48h": round(float(mte[7]), 1),
        })

    # 5. Per-storm forecast windows.
    storms = []
    for target_sid in STORM_IDS:
        mask = sid == target_sid
        idx = np.where(mask)[0]
        if len(idx) == 0:
            raise SystemExit(f"storm {target_sid} not found in test split")
        storm = tracks.get(target_sid, [])
        observed = sorted(storm, key=lambda r: r["time"])
        name = names.get(target_sid, target_sid)

        forecasts = []
        for i in idx:
            init = _iso_ns(int(t0_ns[i]))
            # observed future positions (targets) with times
            tg_times = [_iso_ns(int(t)) for t in target_ns[i]]
            tg = preds[list(preds)[0]]["targets"][i]
            tg_lon = [float(lo) - 360.0 if lo > 180.0 else float(lo) for lo in tg[:, 1]]
            models = {}
            for tag in CHECKPOINTS:
                pts = preds[tag]["positions"][i]
                pts_lon = [float(lo) - 360.0 if lo > 180.0 else float(lo) for lo in pts[:, 1]]
                err = pairwise_errors_km(
                    preds[tag]["positions"][i:i + 1],
                    preds[tag]["targets"][i:i + 1])[0]
                models[tag] = {
                    "points": [[round(float(pts[k, 0]), 4), round(pts_lon[k], 4)]
                               for k in range(8)],
                    "errors": [round(float(e), 1) for e in err],
                }
            forecasts.append({
                "init": init,
                "k": int(sample_id[i].rsplit("_", 1)[-1][1:]),
                "targets": {
                    "time": tg_times,
                    "points": [[round(float(tg[k, 0]), 4), round(tg_lon[k], 4)]
                               for k in range(8)],
                },
                "models": models,
            })

        # observed sorted by time; keep only finite lat/lon
        storms.append({
            "id": target_sid,
            "name": name,
            "season": int(season[idx[0]]),
            "observed": [{"time": r["time"], "lat": round(r["lat"], 4),
                          "lon": round(r["lon"], 4), "wind": r["wind"],
                          "pressure": r["pressure"]} for r in observed],
            "forecasts": forecasts,
        })
        print(f"[storm] {target_sid}: {len(observed)} obs, {len(forecasts)} forecasts")

    # 6. Write JSON.
    out = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "interval_hours": 6.0,
            "forecast_steps": 8,
            "horizons_hours": list(HORIZON_HOURS),
            "wind_source": "USA_WIND (knots, 1-minute sustained)",
            "pressure_source": "USA_PRES (mb)",
            "split": "test (2021-2024)",
            "lon_convention": "degrees_east (-180..180)",
        },
        "models": [
            {"id": tag, "architecture": MODEL_LABELS[tag][0],
             "strategy": MODEL_LABELS[tag][1],
             "label": f"{MODEL_LABELS[tag][0]} · {MODEL_LABELS[tag][1]}"}
            for tag in CHECKPOINTS
        ],
        "storms": storms,
        "error_by_lead": error_by_lead,
        "model_table": model_table,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[done] wrote {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
