"""Reproduce the completed real-call OMP-initialized sparse RCP benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import signal as sps

from rcp.baselines import omp
from rcp.data.bat import load_signal, prepare_real
from rcp.experiments.methods import run_bp, run_mp, run_omp, run_vmd
from rcp.io import acquire_bat_recording, run_metadata
from rcp.metrics import nmse_db
from rcp.preprocessing import analytic_unit, estimate_fundamental_band, zero_phase_bandpass
from rcp.pursuit import rcp
from rcp.search import Grids

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "best_config.json").read_text())
METHODS = ("OMP", "MP", "BP (IST)", "VMD")


def prepare(path: Path) -> dict:
    """Prepare the real call with the same A/B/C protocol as ``rcp-bat``."""
    fs, x = load_signal(str(path), 1.0 / 7e-6)
    xs, fs_eq = prepare_real(x, fs)
    s, scale = analytic_unit(xs)
    x = xs / scale
    lo, hi = estimate_fundamental_band(x, fs_eq)
    ref = sps.hilbert(zero_phase_bandpass(x, fs_eq, lo, hi, 4))
    return {
        "s": s,
        "ref": ref,
        "sf": ref / float(np.linalg.norm(ref)),
        "band_hz": [lo, hi],
        "fs_eq": fs_eq,
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def baselines(signal, k: int, grids: Grids, sigma: float, cache: dict) -> dict[str, np.ndarray]:
    """OMP, MP, BP (IST) and VMD reconstructions, caching BP across K."""
    if "bp" not in cache:
        cache["bp"] = run_bp(signal, grids)[0]
    return {
        "OMP": run_omp(signal, k, grids, sigma),
        "MP": run_mp(signal, k, grids, sigma),
        "BP (IST)": cache["bp"],
        "VMD": run_vmd(signal, k),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default="bat_echo.mat", help="SPIB recording; downloaded if missing")
    parser.add_argument("--outdir", default=str(ROOT / "results"))
    args = parser.parse_args()
    path = Path(args.file)
    if not path.exists():
        path = Path(acquire_bat_recording(str(path)))
    data = prepare(path)
    grids = Grids.build(CONFIG["sigma"])
    caches = {"raw": {}, "filtered": {}}
    records = []
    for k in CONFIG["k"]:
        recon, filtered_recon = [], []
        baseline_recons = {}
        for label, signal in (("raw", data["s"]), ("filtered", data["sf"])):
            theta = omp(signal, k, grids.t_omp, grids.c, grids.f_omp, CONFIG["sigma"])[1]
            result = rcp(
                signal,
                k,
                grids.t_rcp,
                grids.c,
                grids.f_rcp,
                sigma=CONFIG["sigma"],
                max_iter=CONFIG["max_iter"],
                theta_init=theta,
            ).reconstruction
            (recon if label == "raw" else filtered_recon).append(result)
            baseline_recons[label] = baselines(signal, k, grids, CONFIG["sigma"], caches[label])
        candidate = {
            "A": nmse_db(data["s"], recon[0]),
            "B": nmse_db(data["ref"], recon[0]),
            "C": nmse_db(data["sf"], filtered_recon[0]),
        }
        baseline_metrics = {
            method: {
                "A": nmse_db(data["s"], baseline_recons["raw"][method]),
                "B": nmse_db(data["ref"], baseline_recons["raw"][method]),
                "C": nmse_db(data["sf"], baseline_recons["filtered"][method]),
            }
            for method in METHODS
        }
        best = {m: min(v[m] for v in baseline_metrics.values()) for m in ("A", "B", "C")}
        gains = {m: best[m] - candidate[m] for m in ("A", "B", "C")}
        if not all(math.isfinite(v) for v in candidate.values()):
            raise ValueError(f"nonfinite NMSE at K={k}")
        records.append(
            {
                "k": k,
                **candidate,
                "best_baseline": best,
                "sota_gain": gains,
                "baselines": baseline_metrics,
            }
        )
    values = [r["sota_gain"][m] for r in records for m in ("A", "B", "C")]
    output = {
        "config": CONFIG,
        "input_sha256": data["input_sha256"],
        "band_hz": data["band_hz"],
        "fs_eq": data["fs_eq"],
        "environment": run_metadata(),
        "records": records,
        "best_against_all_cells": sum(v >= -1e-12 for v in values),
        "mean_sota_gain_abc": float(np.mean(values)),
        "worst_sota_gain_abc": float(np.min(values)),
        "caveat": "Single real sample without ground truth; Method B remains behind BP (IST).",
    }
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    destination = outdir / "reproduction.json"
    destination.write_text(json.dumps(output, indent=2, allow_nan=False))
    print(
        json.dumps(
            {
                "best_against_all_cells": output["best_against_all_cells"],
                "mean_sota_gain_abc": output["mean_sota_gain_abc"],
                "worst_sota_gain_abc": output["worst_sota_gain_abc"],
                "output": str(destination),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
