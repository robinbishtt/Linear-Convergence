"""Figures of the stress test."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from rcp.constants import FS, N
from rcp.data.bat import FS_SIM
from rcp.experiments.methods import FIXED_K_METHODS
from rcp.plotting.style import (
    DIV_CMAP,
    INK,
    INK2,
    METHOD_STYLE,
    NOISE_GREY,
    SEQ_CMAP,
    SURFACE,
    apply_rc,
    style_axes,
)
from rcp.plotting.tf import stft_magnitude

if TYPE_CHECKING:
    from rcp.experiments.stress import ExampleTrial, StressResults

PANEL_TITLES = (
    "One linear chirp",
    "Two crossing chirps",
    "Bat sweep + harmonics",
    "Stationary tones",
    "Sinusoidal FM",
    "Short bursts",
    "Bat fundamental, prefiltered",
)
WINDOWS = {
    0: (180, 310),
    1: (200, 330),
    2: (250, 380),
    3: (200, 330),
    4: (200, 330),
    5: (130, 260),
    6: (250, 380),
}


def _panel_grid(title: str, n_panels: int = 8, figsize: tuple[float, float] = (17, 8.4)):
    fig, axs = plt.subplots(2, 4, figsize=figsize, layout="constrained")
    fig.suptitle(title, fontsize=14)
    return fig, axs.ravel()[:n_panels]


def plot_advantage_heatmap(res: StressResults, path: str) -> None:
    """Mean dB advantage of RCP over the best other fixed-K method, per family, SNR and K."""
    apply_rc()
    ks, snrs = res.ks, res.snrs
    norm = TwoSlopeNorm(vmin=-10, vcenter=0, vmax=10)
    fig, axs = _panel_grid("Where RCP beats the best fixed-K competitor, and where it does not")
    im = None
    for n, f in enumerate(res.families):
        ax = axs[n]
        z = np.array([[res.advantage(f, s, k)[0] for k in ks] for s in snrs])
        im = ax.imshow(z, origin="lower", cmap=DIV_CMAP, norm=norm, aspect="auto")
        for i in range(len(snrs)):
            for j in range(len(ks)):
                v = z[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:+.1f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=SURFACE if abs(v) > 7 else INK,
                )
        ax.set_xticks(range(len(ks)), [str(k) for k in ks])
        ax.set_yticks(range(len(snrs)), [str(s) for s in snrs])
        ax.set_xlabel("Number of components K")
        if n % 4 == 0:
            ax.set_ylabel("Input SNR (dB)")
        ax.set_title(f"({chr(97 + f)}) {PANEL_TITLES[f]}", loc="left")
        ax.tick_params(colors=INK2, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    for ax in axs[len(res.families) :]:
        ax.axis("off")
    legend_ax = axs[-1]
    cb = fig.colorbar(im, ax=legend_ax, location="left", fraction=0.5, shrink=0.9, pad=0.0)
    cb.set_label("Best of OMP, MP, VMD minus RCP (dB)")
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, length=0)
    legend_ax.text(
        0.02,
        0.5,
        "Blue: RCP lower NMSE\nOrange: another method lower\nCell = mean over trials, reference =\n"
        "noise-free signal; colour saturates at +-10 dB",
        transform=legend_ax.transAxes,
        va="center",
        fontsize=10.5,
        color=INK2,
    )
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_nmse_vs_k(res: StressResults, path: str, snr: int) -> None:
    """NMSE of each method as a function of K at one input SNR, with BP and input references."""
    apply_rc()
    ks = res.ks
    x = np.arange(len(ks))
    fig, axs = _panel_grid(f"Reconstruction error versus number of components (input SNR {snr} dB)")
    for n, f in enumerate(res.families):
        ax = axs[n]
        style_axes(ax, grid=True)
        for m in FIXED_K_METHODS:
            a = np.array([res.errors(f, snr, k)[:, FIXED_K_METHODS.index(m)] for k in ks]).T
            mu, sd = np.nanmean(a, 0), np.nanstd(a, 0)
            c, mk, ls = METHOD_STYLE[m]
            ax.fill_between(x, mu - sd, mu + sd, color=c, alpha=0.12, lw=0)
            ax.plot(
                x,
                mu,
                color=c,
                ls=ls,
                lw=2,
                marker=mk,
                ms=7,
                mec=SURFACE,
                mew=1.2,
                zorder=3 if m == "RCP" else 2,
            )
        ax.axhline(res.bp(f, snr)[0], color=METHOD_STYLE["BP (IST)"][0], ls="--", lw=2)
        ax.axhline(res.noisy(f, snr), color=INK2, ls=":", lw=2)
        ax.set_xticks(x, [str(k) for k in ks])
        ax.set_xlabel("Number of components K")
        if n % 4 == 0:
            ax.set_ylabel("NMSE vs noise-free signal (dB)")
        ax.set_title(f"({chr(97 + f)}) {PANEL_TITLES[f]}", loc="left")
    for ax in axs[len(res.families) :]:
        ax.axis("off")
    handles = [
        Line2D(
            [0],
            [0],
            color=METHOD_STYLE[m][0],
            marker=METHOD_STYLE[m][1],
            ls=METHOD_STYLE[m][2],
            lw=2,
            ms=8,
            mec=SURFACE,
            mew=1.2,
            label=m,
        )
        for m in FIXED_K_METHODS
    ] + [
        Line2D(
            [0], [0], color=METHOD_STYLE["BP (IST)"][0], ls="--", lw=2, label="BP (IST), hundreds of atoms"
        ),
        Line2D([0], [0], color=INK2, ls=":", lw=2, label="Noisy input, no processing"),
    ]
    axs[-1].axis("off")
    axs[-1].legend(handles=handles, loc="center left", frameon=False, fontsize=11)
    axs[-1].text(
        0.02,
        0.03,
        f"Input SNR = {snr} dB. Lines: mean over trials,\nband: one standard deviation.\nLower is better.",
        transform=axs[-1].transAxes,
        fontsize=10.5,
        color=INK2,
    )
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_waveforms(examples: Sequence[ExampleTrial], path: str) -> None:
    """Real part of the noise-free signal, the input, RCP and the best other method (zoomed)."""
    apply_rc()
    fig, axs = _panel_grid("Signal waveforms (real part, zoom on 130 samples), input and reconstructions")
    for ax, ex in zip(axs, examples, strict=False):
        a0, a1 = WINDOWS[ex.family]
        fs = FS_SIM if ex.is_bat else FS
        tt = np.arange(N)[a0:a1] / fs
        scale, label = (1e3, "Time (ms)") if ex.is_bat else (1.0, "Time (s)")
        style_axes(ax)
        ax.plot(tt * scale, ex.s.real[a0:a1], color=NOISE_GREY, lw=1.0, zorder=1)
        ax.plot(tt * scale, ex.truth.real[a0:a1], color=INK, lw=2.6, zorder=2)
        ax.plot(tt * scale, ex.recon["RCP"].real[a0:a1], color=METHOD_STYLE["RCP"][0], lw=1.7, zorder=4)
        o = ex.other
        ax.plot(tt * scale, ex.recon[o].real[a0:a1], color=METHOD_STYLE[o][0], lw=1.6, ls="--", zorder=3)
        ax.set_xlabel(label)
        if ex.family % 4 == 0:
            ax.set_ylabel("Amplitude (normalised)")
        ax.set_title(f"({chr(97 + ex.family)}) {PANEL_TITLES[ex.family]}, K = {ex.k}", loc="left")
        ax.text(
            0.99,
            0.02,
            f"NMSE: RCP {ex.nmse['RCP']:.1f} dB, {o} {ex.nmse[o]:.1f} dB",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9.5,
            color=INK2,
            bbox={"fc": SURFACE, "ec": "none", "alpha": 0.85, "pad": 1.5},
        )
    legend_ax = axs[-1]
    legend_ax.axis("off")
    handles = [
        Line2D([0], [0], color=NOISE_GREY, lw=2, label="Input"),
        Line2D([0], [0], color=INK, lw=2, label="Noise-free signal"),
        Line2D([0], [0], color=METHOD_STYLE["RCP"][0], lw=2, label="RCP reconstruction"),
        Line2D([0], [0], color=INK2, lw=2, ls="--", label="Best of OMP, MP, VMD (dashed, name in panel)"),
    ]
    legend_ax.legend(handles=handles, loc="center left", frameon=False, fontsize=11)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_timefreq(examples: Sequence[ExampleTrial], path: str) -> None:
    """Time-frequency magnitude of the target, input, RCP and best other method per family."""
    apply_rc()
    n = len(examples)
    fig, axs = plt.subplots(n, 4, figsize=(15, 3.1 * n), layout="constrained")
    axs = np.atleast_2d(axs)
    cols = ("Noise-free signal", "Input", "RCP", "Best of OMP, MP, VMD")
    im = None
    for i, ex in enumerate(examples):
        fs = FS_SIM if ex.is_bat else FS
        tu, fu, tl, fl = (
            (1e3, 1e-3, "Time (ms)", "Frequency (kHz)")
            if ex.is_bat
            else (1.0, 1.0, "Time (s)", "Frequency (Hz)")
        )
        sigs = (ex.truth, ex.s, ex.recon["RCP"], ex.recon[ex.other])
        ref = np.max(stft_magnitude(ex.truth, fs)[2])
        fmax = 0.5 * fs * (0.5 if ex.is_bat else 1.0)
        for j, sg in enumerate(sigs):
            ax = axs[i, j]
            t, f, z = stft_magnitude(sg, fs, fmax)
            db = 20 * np.log10(np.maximum(z / ref, 1e-4))
            im = ax.pcolormesh(
                t * tu, f * fu, db, cmap=SEQ_CMAP, vmin=-40, vmax=0, shading="auto", rasterized=True
            )
            ax.tick_params(labelsize=10, colors=INK2)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(cols[j], loc="left")
            if i == n - 1:
                ax.set_xlabel(tl)
            if j == 0:
                ax.set_ylabel(f"({chr(97 + ex.family)}) {PANEL_TITLES[ex.family]}\n{fl}", fontsize=11)
            if j == 3:
                ax.text(
                    0.98,
                    0.95,
                    ex.other,
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=10,
                    color=INK,
                    bbox={"fc": SURFACE, "ec": "none", "alpha": 0.85, "pad": 1.5},
                )
    assert im is not None
    cb = fig.colorbar(im, ax=axs, location="right", shrink=0.5, pad=0.02)
    cb.set_label("Magnitude relative to the noise-free peak (dB)")
    plt.setp(cb.outline, visible=False)
    cb.ax.tick_params(colors=INK2, length=0)
    fig.suptitle("Time-frequency maps of the signal families (input SNR 10 dB)", fontsize=14)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_atoms_runtime(res: StressResults, path: str, snr: int) -> None:
    """Atoms used by RCP and BP (IST), and run time of every method."""
    apply_rc()
    ks = res.ks
    fams = res.families
    x = np.arange(len(fams))
    w = 0.38
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.4), layout="constrained")
    ax = axs[0]
    style_axes(ax, grid=True)
    rcp_k = []
    for f in fams:
        mu = [np.nanmean(res.errors(f, snr, k)[:, 0]) for k in ks]
        rcp_k.append(ks[int(np.argmin(mu))])
    bp_atoms = [res.bp(f, snr)[1] for f in fams]
    ax.bar(x - w / 2, rcp_k, w, color=METHOD_STYLE["RCP"][0], label="RCP (K at lowest error)")
    ax.bar(x + w / 2, bp_atoms, w, color=METHOD_STYLE["BP (IST)"][0], label="BP (IST), non-zero atoms")
    ax.set_yscale("log")
    ax.set_ylim(1, 3000)
    ax.set_xticks(x, [PANEL_TITLES[f].replace(", ", ",\n").replace(" + ", " +\n") for f in fams], fontsize=9)
    ax.set_ylabel("Number of atoms (log scale)")
    ax.set_title(f"(a) Atoms at {snr} dB input SNR (K = {max(ks)} is the largest tested)", loc="left")
    ax.legend(frameon=False, loc="upper left")
    for xi, v in zip(x - w / 2, rcp_k, strict=True):
        ax.text(xi, v * 1.12, f"{v}", ha="center", fontsize=9.5, color=INK)
    for xi, nb in zip(x + w / 2, bp_atoms, strict=True):
        ax.text(xi, nb * 1.12, f"{nb:.0f}", ha="center", fontsize=9.5, color=INK)

    ax = axs[1]
    style_axes(ax, grid=True)
    k_lo = 4 if 4 in ks else min(ks)
    k_hi = 12 if 12 in ks else max(ks)
    xx = np.arange(len(FIXED_K_METHODS))
    for i, (k_bar, off) in enumerate(((k_lo, -w / 2), (k_hi, w / 2))):
        vals = [res.mean_time(m, k_bar) for m in FIXED_K_METHODS]
        bars = ax.bar(
            xx + off,
            vals,
            w,
            color=[METHOD_STYLE[m][0] for m in FIXED_K_METHODS],
            alpha=0.55 if i == 0 else 1.0,
            edgecolor=SURFACE,
        )
        for b, tv in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, tv * 1.1, f"{tv:.2f}", ha="center", fontsize=9, color=INK)
    bp_t = res.mean_time("BP (IST)")
    ax.bar(len(FIXED_K_METHODS), bp_t, 2 * w, color=METHOD_STYLE["BP (IST)"][0], edgecolor=SURFACE)
    ax.text(len(FIXED_K_METHODS), bp_t * 1.1, f"{bp_t:.2f} (any K)", ha="center", fontsize=9, color=INK)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(FIXED_K_METHODS) + 1), [*FIXED_K_METHODS, "BP (IST)"])
    ax.set_ylabel("Time per call (s, log scale)")
    ax.set_title("(b) Run time per reconstruction on the machine that ran the test", loc="left")
    ax.legend(
        handles=[
            Patch(fc=INK2, alpha=0.55, label=f"K = {k_lo} (light bars)"),
            Patch(fc=INK2, label=f"K = {k_hi} (dark bars)"),
        ],
        frameon=False,
        loc="upper left",
    )
    fig.suptitle("Sparsity and cost of RCP compared with the baselines", fontsize=14)
    fig.savefig(path, dpi=300)
    plt.close(fig)


__all__ = [
    "plot_advantage_heatmap",
    "plot_atoms_runtime",
    "plot_nmse_vs_k",
    "plot_timefreq",
    "plot_waveforms",
]
