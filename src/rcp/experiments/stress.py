"""Stress test on synthetic signals: where does RCP win, and where does it lose?"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp_
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import signal as sps

from rcp.data.bat import FS_SIM
from rcp.data.synthetic import BAT_FAMILIES, FAMILIES, add_noise, make_clean, unit_rng
from rcp.experiments.methods import FIXED_K_METHODS, run_bp, run_mp, run_omp, run_rcp, run_vmd
from rcp.io import Tee, configure_logging, download, run_metadata
from rcp.metrics import nmse_db
from rcp.preprocessing import estimate_fundamental_band, zero_phase_bandpass
from rcp.search import Grids

K_LIST = (1, 2, 3, 4, 5, 6, 8, 10, 12)
SNR_LIST = (0, 5, 10, 20, 30)
BANDPASS_ORDER = 4  # Butterworth order of the prefiltered family
EXAMPLE_K = {0: 3, 1: 8, 2: 8, 3: 4, 4: 6, 5: 6, 6: 3}  # K of the example waveforms
EXAMPLE_SNR = 10  # SNR of the example waveforms and of the line plots [dB]


@dataclass
class StressConfig:
    """Settings of one stress-test run."""

    trials: int = 6
    sigma: float = 0.1
    k: tuple[int, ...] = K_LIST
    snr: tuple[int, ...] = SNR_LIST
    families: tuple[int, ...] = tuple(range(len(FAMILIES)))
    procs: int = 2
    outdir: str = "."
    quick: bool = False

    def resolved(self) -> StressConfig:
        """Configuration with the ``quick`` preset applied."""
        if not self.quick:
            return self
        return StressConfig(2, self.sigma, (2, 4, 8), (0, 10, 30), self.families, self.procs, self.outdir)


@dataclass
class Prepared:
    """Input and target of one cell, both unit-normalised analytic signals."""

    s: NDArray[np.complex128]
    truth: NDArray[np.complex128]
    band: tuple[float, float] | None


def prepare_unit(family: int, snr_db: int, trial: int) -> Prepared | None:
    """Noisy input and noise-free target of one (family, SNR, trial) cell."""
    rng = unit_rng(family, snr_db, trial)
    clean, fund = make_clean(family, rng)
    x = add_noise(clean, snr_db, rng)
    scale = float(np.linalg.norm(sps.hilbert(x)))
    xn = x / scale
    if fund is None:
        return Prepared(sps.hilbert(xn), sps.hilbert(clean / scale), None)
    lo, hi = estimate_fundamental_band(xn, FS_SIM)
    if not (0.0 < lo < hi < FS_SIM / 2):
        return None
    xf = zero_phase_bandpass(xn, FS_SIM, lo, hi, BANDPASS_ORDER)
    cf = float(np.linalg.norm(sps.hilbert(xf)))
    return Prepared(sps.hilbert(xf) / cf, sps.hilbert(fund / scale) / cf, (lo, hi))


def _limit_threads() -> None:
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)
    except ImportError:
        pass


def run_unit(job: tuple[int, int, int, float, tuple[int, ...]]) -> tuple[str, dict[str, Any]]:
    """Run every method on one (family, SNR, trial) cell."""
    family, snr, trial, sigma, ks = job
    key = f"{family}|{snr}|{trial}|{sigma}"
    prep = prepare_unit(family, snr, trial)
    if prep is None:
        return key, {"bandfail": True}
    s, truth = prep.s, prep.truth
    grids = Grids.build(sigma)
    rec: dict[str, Any] = {"nmse": {}, "time": {}}
    t0 = time.time()
    s_bp, coeffs = run_bp(s, grids)
    rec["bp"] = [float(nmse_db(truth, s_bp)), int(np.sum(np.abs(coeffs) > 1e-8))]
    rec["time"]["BP (IST)"] = time.time() - t0
    rec["noisy"] = float(nmse_db(truth, s))
    for k in ks:
        runners = {
            "RCP": lambda k=k: run_rcp(s, k, grids, sigma),
            "OMP": lambda k=k: run_omp(s, k, grids, sigma),
            "MP": lambda k=k: run_mp(s, k, grids, sigma),
            "VMD": lambda k=k: run_vmd(s, k),
        }
        errs, times = {}, {}
        for name in FIXED_K_METHODS:
            t1 = time.time()
            try:
                errs[name] = float(nmse_db(truth, runners[name]()))
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                errs[name] = float("nan")
            times[name] = time.time() - t1
        rec["nmse"][str(k)] = errs
        rec["time"][str(k)] = times
    return key, rec


@dataclass
class StressResults:
    """Records of all cells of a stress-test run."""

    units: dict[str, dict[str, Any]]
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.failed: dict[tuple[int, int], int] = {}
        self._cells: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for key, rec in self.units.items():
            fam, snr, _, _ = key.split("|")
            cell = (int(fam), int(snr))
            if rec.get("bandfail"):
                self.failed[cell] = self.failed.get(cell, 0) + 1
            else:
                self._cells.setdefault(cell, []).append(rec)

    @property
    def families(self) -> list[int]:
        return sorted({f for f, _ in self._cells})

    @property
    def snrs(self) -> list[int]:
        return sorted({s for _, s in self._cells})

    @property
    def ks(self) -> list[int]:
        return sorted({int(k) for recs in self._cells.values() for r in recs for k in r["nmse"]})

    def errors(self, family: int, snr: int, k: int) -> NDArray[np.float64]:
        """NMSE (dB) of the fixed-``K`` methods, shape ``(trials, len(FIXED_K_METHODS))``."""
        return np.array([[r["nmse"][str(k)][m] for m in FIXED_K_METHODS] for r in self._cells[(family, snr)]])

    def advantage(self, family: int, snr: int, k: int) -> tuple[float, float]:
        """Mean dB advantage of RCP over the best other fixed-``K`` method and its win rate."""
        a = self.errors(family, snr, k)
        diff = np.nanmin(a[:, 1:], axis=1) - a[:, 0]
        return float(np.mean(diff)), float(np.mean(diff > 0))

    def bp(self, family: int, snr: int) -> tuple[float, float]:
        """Mean NMSE (dB) and mean number of non-zero atoms of BP (IST)."""
        recs = self._cells[(family, snr)]
        return float(np.mean([r["bp"][0] for r in recs])), float(np.mean([r["bp"][1] for r in recs]))

    def noisy(self, family: int, snr: int) -> float:
        """Mean NMSE (dB) of the unprocessed input."""
        return float(np.mean([r["noisy"] for r in self._cells[(family, snr)]]))

    def mean_time(self, method: str, k: int | None = None) -> float:
        """Mean run time [s] of a method at ``k`` (BP (IST) ignores ``k``)."""
        key = "BP (IST)" if k is None else str(k)
        vals = [
            (r["time"][key] if k is None else r["time"][key][method])
            for recs in self._cells.values()
            for r in recs
            if key in r["time"]
        ]
        return float(np.mean(vals))

    def save(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump({"meta": self.meta, "units": self.units}, fh)

    @classmethod
    def load(cls, path: str) -> StressResults:
        with open(path) as fh:
            raw = json.load(fh)
        return cls(raw["units"], raw.get("meta", {}))


def run_stress(cfg: StressConfig, log: Any = print) -> StressResults:
    """Run all cells, in parallel when ``cfg.procs > 1``."""
    cfg = cfg.resolved()
    jobs = [
        (f, sn, tr, cfg.sigma, tuple(cfg.k))
        for f in cfg.families
        for sn in cfg.snr
        for tr in range(cfg.trials)
    ]
    log(
        f"stress test: {len(cfg.families)} families x {len(cfg.snr)} SNR x {len(cfg.k)} K x "
        f"{cfg.trials} trials, sigma = {cfg.sigma}"
    )
    units: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    if cfg.procs > 1:
        with mp_.Pool(cfg.procs, initializer=_limit_threads) as pool:
            for i, (key, rec) in enumerate(pool.imap_unordered(run_unit, jobs)):
                units[key] = rec
                if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                    log(f"  {i + 1}/{len(jobs)} done, {time.time() - t0:.0f} s")
    else:
        for i, job in enumerate(jobs):
            key, rec = run_unit(job)
            units[key] = rec
            if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                log(f"  {i + 1}/{len(jobs)} done, {time.time() - t0:.0f} s")
    meta = run_metadata()
    meta["config"] = {
        "trials": cfg.trials,
        "sigma": cfg.sigma,
        "k": list(cfg.k),
        "snr": list(cfg.snr),
        "families": list(cfg.families),
    }
    return StressResults(units, meta)


def stress_report(res: StressResults) -> str:
    """Text report: advantage tables, loss list, best-K summary and run times."""
    ks, snrs = res.ks, res.snrs
    out = [f"Prefilter band estimation failed (family, SNR): count -> {res.failed}", ""]
    out.append("Entry = mean(best of OMP/MP/VMD NMSE - RCP NMSE) in dB over trials; >0 means RCP is better.")
    out.append("In brackets: fraction of trials where RCP is the best of the four fixed-K methods.")
    out.append("")
    for f in res.families:
        out.append(f"=== {f + 1} {FAMILIES[f]} ===")
        out.append("SNR\\K   " + "".join(f"{k:>14d}" for k in ks))
        for s in snrs:
            line = f"{s:>3d} dB  "
            for k in ks:
                mu, win = res.advantage(f, s, k)
                line += f"{mu:+7.1f} [{win:.2f}]".rjust(14)
            out.append(line)
        out.append("")
    out.append("Cells where the best competitor beats RCP on average by more than 0.5 dB")
    for f in res.families:
        for s in snrs:
            for k in ks:
                if res.advantage(f, s, k)[0] < -0.5:
                    mean_nmse = np.nanmean(res.errors(f, s, k), axis=0)
                    out.append(
                        f"  {FAMILIES[f]:<32s} SNR {s:>2d} K={k:<2d}  "
                        + "  ".join(f"{m} {v:6.1f}" for m, v in zip(FIXED_K_METHODS, mean_nmse, strict=True))
                    )
    out += ["", "Best RCP NMSE over K, versus BP (IST) and the input itself (mean over trials)"]
    for f in res.families:
        for s in snrs:
            best_nmse = np.array([np.nanmean(res.errors(f, s, k)[:, 0]) for k in ks])
            bp, nz = res.bp(f, s)
            out.append(
                f"{FAMILIES[f]:<32s} SNR {s:>2d}: RCP best {np.min(best_nmse):6.1f} dB "
                f"at K={ks[int(np.argmin(best_nmse))]:<2d} "
                f"| BP {bp:6.1f} dB ({nz:.0f} atoms) | input {res.noisy(f, s):6.1f} dB"
            )
    out += ["", "Run time per call (s)"]
    for k in (4, 12):
        if k in ks:
            out.append(f"K={k}: " + "  ".join(f"{m} {res.mean_time(m, k):.2f}" for m in FIXED_K_METHODS))
    out.append(f"BP (IST): {res.mean_time('BP (IST)'):.2f}")
    return "\n".join(out)


@dataclass
class ExampleTrial:
    """One example cell with the reconstructions of all fixed-``K`` methods."""

    family: int
    k: int
    s: NDArray[np.complex128]
    truth: NDArray[np.complex128]
    recon: dict[str, NDArray[np.complex128]]
    nmse: dict[str, float]

    @property
    def other(self) -> str:
        """Best of OMP, MP and VMD for this example."""
        return min(("OMP", "MP", "VMD"), key=lambda m: self.nmse[m])

    @property
    def is_bat(self) -> bool:
        return self.family in BAT_FAMILIES


def example_trial(
    family: int,
    snr_db: int = EXAMPLE_SNR,
    k: int | None = None,
    sigma: float = 0.1,
    grids: Grids | None = None,
    trial: int = 0,
) -> ExampleTrial:
    """Reconstructions of one cell, used by the waveform and time-frequency figures."""
    prep = prepare_unit(family, snr_db, trial)
    if prep is None:
        raise ValueError("passband could not be estimated for this cell")
    k = EXAMPLE_K[family] if k is None else k
    grids = grids or Grids.build(sigma)
    s, truth = prep.s, prep.truth
    recon = {
        "RCP": run_rcp(s, k, grids, sigma),
        "OMP": run_omp(s, k, grids, sigma),
        "MP": run_mp(s, k, grids, sigma),
        "VMD": run_vmd(s, k),
    }
    return ExampleTrial(family, k, s, truth, recon, {m: nmse_db(truth, r) for m, r in recon.items()})


def make_figures(
    res: StressResults, outdir: str, examples: Sequence[ExampleTrial] | None = None
) -> list[str]:
    """Write all stress-test figures into ``outdir`` and return their paths."""
    from rcp.plotting import stress as fig

    os.makedirs(outdir, exist_ok=True)
    written: list[str] = []

    def emit(name: str, draw: Callable[[str], None]) -> None:
        path = os.path.join(outdir, name)
        draw(path)
        written.append(path)

    emit("Fig_Stress_Heatmap.png", lambda p: fig.plot_advantage_heatmap(res, p))
    if EXAMPLE_SNR in res.snrs:
        emit("Fig_Stress_NMSE_vs_K.png", lambda p: fig.plot_nmse_vs_k(res, p, EXAMPLE_SNR))
        emit("Fig_Stress_Atoms_Runtime.png", lambda p: fig.plot_atoms_runtime(res, p, EXAMPLE_SNR))
    if examples:
        emit("Fig_Stress_Waveforms.png", lambda p: fig.plot_waveforms(examples, p))
        emit("Fig_Stress_TimeFreq.png", lambda p: fig.plot_timefreq(examples, p))
    return written


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Synthetic stress test of RCP against OMP, MP, BP (IST) and VMD."
    )
    ap.add_argument("--quick", action="store_true", help="2 trials, K in {2, 4, 8}, SNR in {0, 10, 30}")
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--sigma", type=float, default=0.1, help="atom width [s]")
    ap.add_argument("--k", type=int, nargs="+", default=list(K_LIST))
    ap.add_argument("--snr", type=int, nargs="+", default=list(SNR_LIST))
    ap.add_argument("--families", type=int, nargs="+", default=list(range(len(FAMILIES))))
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--outdir", default=".")
    ap.add_argument(
        "--from-json", default=None, help="skip the run and rebuild report and figures from a saved result"
    )
    ap.add_argument("--no-examples", action="store_true", help="skip the waveform and time-frequency figures")
    return ap


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (``rcp-stress``)."""
    args, unknown = build_parser().parse_known_args(argv)
    if unknown and not (len(unknown) == 2 and unknown[0] == "-f"):
        print(f"ignoring unknown arguments: {unknown}", file=sys.stderr)
    os.makedirs(args.outdir, exist_ok=True)
    configure_logging()
    if args.from_json:
        res = StressResults.load(args.from_json)
        sigma = float(res.meta.get("config", {}).get("sigma", args.sigma))
    else:
        cfg = StressConfig(
            args.trials,
            args.sigma,
            tuple(args.k),
            tuple(args.snr),
            tuple(args.families),
            args.procs,
            args.outdir,
            args.quick,
        )
        res = run_stress(cfg, log=lambda m: print(m, flush=True))
        sigma = cfg.sigma
        res.save(os.path.join(args.outdir, "stress_results.json"))
    report_path = os.path.join(args.outdir, "stress_report.txt")
    tee = Tee(report_path)
    sys.stdout = tee
    try:
        print(stress_report(res))
    finally:
        sys.stdout = tee.stream
        tee.close()
    examples = None
    if not args.no_examples and EXAMPLE_SNR in res.snrs and all(f in res.families for f in EXAMPLE_K):
        grids = Grids.build(sigma)
        examples = [example_trial(f, EXAMPLE_SNR, sigma=sigma, grids=grids) for f in sorted(EXAMPLE_K)]
    figs = make_figures(res, args.outdir, examples)
    files = [report_path, *figs]
    if not args.from_json:
        files.append(os.path.join(args.outdir, "stress_results.json"))
    print("saved:", ", ".join(files))
    download(files)


if __name__ == "__main__":
    main()
