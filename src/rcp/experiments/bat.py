"""Bat benchmark: NMSE of RCP, OMP, MP, BP (IST) and VMD on a bat call."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import signal as sps

from rcp.constants import SEED, SIGMA, N
from rcp.data.bat import (
    DATA_FS,
    F_END,
    F_START,
    FS_SIM,
    H_AMP,
    load_signal,
    prepare_real,
    simulate_bat_call,
)
from rcp.experiments.methods import BP_FRAC, BP_ITERS, VMD_ALPHA, VMD_TAU, run_methods
from rcp.io import Tee, acquire_bat_recording, configure_logging, download, run_metadata
from rcp.metrics import nmse_db
from rcp.plotting.bat import plot_diagnostic, plot_heatmaps, plot_nmse_order
from rcp.preprocessing import analytic_unit, estimate_fundamental_band, zero_phase_bandpass
from rcp.search import Grids

ORDERS = (2, 4, 6)  # Butterworth orders of the sensitivity table
MAIN_ORDER = 4  # Butterworth order of the main table

Trial = dict[Any, float]


@dataclass
class BatConfig:
    """Settings of one run of the bat benchmark."""

    file: str | None = None  # recording; downloaded when None
    fs: float = DATA_FS  # sampling rate for files that carry none [Hz]
    var: str | None = None  # variable name inside a .mat file
    sim: bool = False  # use the simulated call instead of a recording
    snr: float = 10.0  # SNR of the simulated call [dB]
    trials: int = 10  # noise realisations of the simulated call
    k: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 6, 8])
    kfig: int = 4  # K shown in the heat-map figure
    fig_input: str = "filtered"  # input of the heat-map figure: filtered or raw
    figs: bool = True
    sigma: list[float] = field(default_factory=lambda: [SIGMA])
    band: tuple[float, float] | None = None  # passband override [kHz]
    out: str = "bat_results.txt"
    outdir: str = "."


def run_trial(
    x: NDArray[np.float64],
    fundamental: NDArray[np.float64] | None,
    fs_eq: float,
    k: int,
    grids: Grids,
    band: tuple[float, float] | None,
    orders: tuple[int, ...],
    sigma: float = SIGMA,
) -> tuple[dict[str, Trial], tuple[float, float], float | None]:
    """Evaluate all methods on one call against every reference."""
    s, scale = analytic_unit(x)
    x = x / scale
    lo, hi = band if band else estimate_fundamental_band(x, fs_eq)
    refs = {o: sps.hilbert(zero_phase_bandpass(x, fs_eq, lo, hi, o)) for o in orders}
    cf = float(np.linalg.norm(refs[MAIN_ORDER]))
    sf = refs[MAIN_ORDER] / cf
    recon = run_methods(s, k, grids, sigma)
    recon_f = run_methods(sf, k, grids, sigma)
    recon["Raw copy"] = s.copy()
    recon_f["Raw copy"] = sf.copy()
    truth = truth_f = None
    if fundamental is not None:
        truth = sps.hilbert(fundamental / scale)
        truth_f = truth / cf
        recon["True fundamental"] = truth.copy()
        recon_f["True fundamental"] = truth_f.copy()
    res: dict[str, Trial] = {}
    for m in recon:
        res[m] = {"A": nmse_db(s, recon[m]), "C": nmse_db(sf, recon_f[m])}
        for o in orders:
            res[m][o] = nmse_db(refs[o], recon[m])
        if truth is not None and truth_f is not None:
            res[m]["T"] = nmse_db(truth, recon[m])
            res[m]["TC"] = nmse_db(truth_f, recon_f[m])
    acc = nmse_db(truth, refs[MAIN_ORDER]) if truth is not None else None
    return res, (lo, hi), acc


def fmt(vals: list[float]) -> str:
    """Mean and standard deviation of ``vals`` as text; ``-inf`` if any value is ``-inf``."""
    v = np.asarray(vals, dtype=float)
    if np.isinf(v).any():
        return "-inf"
    if len(v) == 1:
        return f"{v[0]:.2f}"
    return f"{v.mean():.2f} +/- {v.std():.2f}"


def format_tables(results: list[dict[str, Trial]], orders: tuple[int, ...], has_truth: bool) -> str:
    """Main NMSE table (Methods A, B, C) and the Butterworth-order sensitivity table."""
    methods = list(results[0].keys())
    cols: list[Any] = ["A", MAIN_ORDER, "C"] + (["T", "TC"] if has_truth else [])
    heads = {
        "A": "A raw/raw",
        MAIN_ORDER: "B raw/filt",
        "C": "C filt/filt",
        "T": "raw/true",
        "TC": "filt/true",
    }
    w = 17
    line = "-" * (18 + w * len(cols))
    out = ["", "NMSE (dB), lower is better"]
    out.append(
        "column = input / reference; filt = zero-phase bandpass, "
        "true = noise-free fundamental (simulation only)"
    )
    out += [line, f"{'Method':<18}" + "".join(f"{heads[c]:>{w}}" for c in cols), line]
    for m in methods:
        if m == "Raw copy":
            out.append(line)
        out.append(f"{m:<18}" + "".join(f"{fmt([r[m][c] for r in results]):>{w}}" for c in cols))
    out.append(line)

    main_methods = [m for m in methods if m not in ("Raw copy", "True fundamental")]
    line2 = "-" * (18 + 18 * len(orders))
    out += ["", "Method B sensitivity to Butterworth order, NMSE (dB)", line2]
    out.append(f"{'Method':<18}" + "".join(f"{'order ' + str(o):>18}" for o in orders))
    out.append(line2)
    for m in main_methods:
        out.append(f"{m:<18}" + "".join(f"{fmt([r[m][o] for r in results]):>18}" for o in orders))
    out.append(line2)
    return "\n".join(out)


def reconstructions(
    x: NDArray[np.float64],
    fs_eq: float,
    band: tuple[float, float] | None,
    k: int,
    grids: Grids,
    sigma: float,
    filtered: bool,
):
    """Input, bandpass reference and reconstructions of all methods for the heat-map figure."""
    s, scale = analytic_unit(x)
    x = x / scale
    lo, hi = band if band else estimate_fundamental_band(x, fs_eq)
    ref = sps.hilbert(zero_phase_bandpass(x, fs_eq, lo, hi, MAIN_ORDER))
    if filtered:
        cf = float(np.linalg.norm(ref))
        rec = {m: v * cf for m, v in run_methods(ref / cf, k, grids, sigma).items()}
    else:
        rec = run_methods(s, k, grids, sigma)
    return s, ref, rec, (lo, hi)


def _finite(v: float) -> float | None:
    return float(v) if np.isfinite(v) else None


def run_bat(cfg: BatConfig, tee: Tee | None = None) -> list[str]:
    """Run the benchmark, print the tables and write logs, JSON and figures."""
    os.makedirs(cfg.outdir, exist_ok=True)

    def out(name: str) -> str:
        return os.path.join(cfg.outdir, name)

    def progress(msg: str) -> None:
        if tee is not None:
            tee.progress(msg)

    band = (1e3 * cfg.band[0], 1e3 * cfg.band[1]) if cfg.band else None
    orders = tuple(sorted(set(ORDERS) | {MAIN_ORDER}))
    xs = None
    if cfg.sim:
        fs_eq = FS_SIM
        print(
            f"SIMULATED bat call: hyperbolic sweep {F_START / 1e3:.0f} -> {F_END / 1e3:.0f} kHz, "
            f"harmonic amplitudes {H_AMP}, fs = {FS_SIM / 1e3:.0f} kHz, N = {N}, "
            f"SNR = {cfg.snr:.0f} dB, {cfg.trials} noise realizations"
        )
    else:
        path = cfg.file or acquire_bat_recording()
        fs, x = load_signal(path, cfg.fs, cfg.var)
        xs, fs_eq = prepare_real(x, fs)
        print(
            f"data: {path}, {len(x)} samples, fs = {fs / 1e3:.1f} kHz; resampled to N = {N} samples, "
            f"effective fs = {fs_eq / 1e3:.1f} kHz"
        )

    plot_args = None
    store: dict[tuple[float, int], list[dict[str, Trial]]] = {}
    records: list[dict[str, Any]] = []
    n = cfg.trials if cfg.sim else 1
    grids: dict[float, Grids] = {}
    for sg, k in [(a, b) for a in cfg.sigma for b in cfg.k]:
        if sg not in grids:
            grids[sg] = Grids.build(sg)
        g = grids[sg]
        results: list[dict[str, Trial]] = []
        bands: list[tuple[float, float]] = []
        accs: list[float] = []
        for i in range(n):
            if cfg.sim:
                call = simulate_bat_call(cfg.snr, np.random.default_rng(SEED + i))
                x_i = call.noisy
                res, bd, acc = run_trial(x_i, call.fundamental, fs_eq, k, g, band, orders, sg)
                if acc is not None:
                    accs.append(acc)
            else:
                assert xs is not None
                x_i = xs
                res, bd, _ = run_trial(x_i, None, fs_eq, k, g, band, orders, sg)
            results.append(res)
            bands.append(bd)
            if plot_args is None:
                plot_args = (x_i, fs_eq, bd)
            records.append(
                {
                    "sigma": sg,
                    "k": k,
                    "trial": i,
                    "band_hz": list(bd),
                    "nmse_db": {m: {str(c): _finite(v) for c, v in r.items()} for m, r in res.items()},
                }
            )
            progress(f"  sigma = {sg}, K = {k}, run {i + 1}/{n} done")
        store[(sg, k)] = results
        lo = np.mean([b[0] for b in bands]) / 1e3
        hi = np.mean([b[1] for b in bands]) / 1e3
        print(f"\n===== atom sigma = {sg}, K = {k} =====")
        print(
            f"Method B pipeline: Butterworth bandpass, order {MAIN_ORDER} (scipy: {2 * MAIN_ORDER} poles), "
            f"passband [{lo:.1f}, {hi:.1f}] kHz at fs = {fs_eq / 1e3:.0f} kHz, zero phase via sosfiltfilt "
            f"(forward and backward pass)"
        )
        print(
            f"K = {k} atoms for RCP, OMP, MP and K = {k} modes for VMD (alpha = {VMD_ALPHA:.0f}, "
            f"tau = {VMD_TAU:.0f}); BP (IST) lambda = {BP_FRAC} * lambda_max, {BP_ITERS} iterations"
        )
        print(format_tables(results, orders, has_truth=cfg.sim))
        if accs:
            print(f"\nfiltered reference vs true fundamental (order {MAIN_ORDER}): {fmt(accs)} dB")

    assert plot_args is not None
    x_p, fs_p, (lo_p, hi_p) = plot_args
    diag = out("bat_diagnostic.png")
    plot_diagnostic(x_p, fs_p, lo_p, hi_p, MAIN_ORDER, diag)
    if not cfg.sim:
        print(
            "\ncheck bat_diagnostic.png: the dashed lines must enclose the fundamental sweep only; "
            "otherwise rerun with --band LO_KHZ HI_KHZ"
        )

    js = out("bat_results.json")
    with open(js, "w") as fh:
        json.dump({"config": asdict(cfg), "meta": run_metadata(), "runs": records}, fh, indent=1)

    files = [out(cfg.out), diag, js]
    if not cfg.figs:
        return files
    if len(cfg.k) >= 3:
        for sg in cfg.sigma:
            p = out(f"Fig_Bat_NMSE_sigma{sg}.png")
            plot_nmse_order(store, sg, cfg.k, cfg.sim, MAIN_ORDER, p)
            files.append(p)
    else:
        print("\nNMSE graph skipped: pass at least three K values, for example --k 1 2 3 4 6 8")
    if cfg.sim:
        x_h = simulate_bat_call(cfg.snr, np.random.default_rng(SEED)).noisy
    else:
        assert xs is not None
        x_h = xs
    sg0 = cfg.sigma[0]
    filtered = cfg.fig_input == "filtered"
    s_h, ref_h, rec_h, bd_h = reconstructions(x_h, fs_eq, band, cfg.kfig, grids[sg0], sg0, filtered)
    inp = "bandpass-filtered recording" if filtered else "raw recording"
    kind = "simulated bat call" if cfg.sim else "bat call"
    heat = out("Fig_Bat_Heatmap.png")
    plot_heatmaps(
        s_h,
        ref_h,
        rec_h,
        fs_eq,
        bd_h,
        f"Time-frequency magnitude of the {kind} and of its reconstructions "
        f"(K = {cfg.kfig}, $\\sigma$ = {sg0}; input: {inp})",
        heat,
    )
    files.append(heat)
    return files


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Bat benchmark of RCP against OMP, MP, BP (IST) and VMD.")
    ap.add_argument("--file", default=None, help="recording (.mat, .wav or text); downloaded if omitted")
    ap.add_argument("--fs", type=float, default=DATA_FS, help="sampling rate for files without one [Hz]")
    ap.add_argument("--var", default=None, help="variable name inside a .mat file")
    ap.add_argument("--sim", action="store_true", help="simulated call instead of a recording")
    ap.add_argument("--snr", type=float, default=10.0, help="SNR of the simulated call [dB]")
    ap.add_argument("--trials", type=int, default=10, help="noise realisations of the simulated call")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8])
    ap.add_argument("--kfig", type=int, default=4, help="K of the heat-map figure")
    ap.add_argument("--fig-input", choices=["filtered", "raw"], default="filtered")
    ap.add_argument("--nofigs", action="store_true", help="skip the figures")
    ap.add_argument("--sigma", type=float, nargs="+", default=[SIGMA], help="atom widths [s]")
    ap.add_argument("--band", type=float, nargs=2, default=None, metavar=("LO_KHZ", "HI_KHZ"))
    ap.add_argument("--out", default="bat_results.txt", help="log file name")
    ap.add_argument("--outdir", default=".", help="directory for all outputs")
    return ap


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (``rcp-bat``)."""
    args, unknown = build_parser().parse_known_args(argv)
    if unknown and not (len(unknown) == 2 and unknown[0] == "-f"):
        print(f"ignoring unknown arguments: {unknown}", file=sys.stderr)
    cfg = BatConfig(
        file=args.file,
        fs=args.fs,
        var=args.var,
        sim=args.sim,
        snr=args.snr,
        trials=args.trials,
        k=args.k,
        kfig=args.kfig,
        fig_input=args.fig_input,
        figs=not args.nofigs,
        sigma=args.sigma,
        band=tuple(args.band) if args.band else None,
        out=args.out,
        outdir=args.outdir,
    )
    os.makedirs(cfg.outdir, exist_ok=True)
    configure_logging()
    tee = Tee(os.path.join(cfg.outdir, cfg.out))
    sys.stdout = tee
    try:
        files = run_bat(cfg, tee)
    finally:
        sys.stdout = tee.stream
        tee.close()
    download(files)


if __name__ == "__main__":
    main()
