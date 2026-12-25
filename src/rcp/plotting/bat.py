"""Figures of the bat benchmark."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy import signal as sps

from rcp.plotting.style import (
    INK2,
    METHOD_ORDER,
    METHOD_STYLE,
    SEQ_CMAP,
    SURFACE,
    apply_rc,
    style_axes,
)
from rcp.plotting.tf import stft_magnitude
from rcp.preprocessing import zero_phase_bandpass


def plot_diagnostic(
    x: NDArray[np.float64], fs_eq: float, lo: float, hi: float, order: int, path: str
) -> None:
    """Spectrograms of the raw call and of its bandpass reference with the passband edges."""
    apply_rc()
    xf = zero_phase_bandpass(x, fs_eq, lo, hi, order)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a, sig, title in zip(ax, (x, xf), ("Raw call", "Method B reference (bandpass)"), strict=True):
        f, t, z = sps.stft(sig, fs=fs_eq, nperseg=64, noverlap=60, nfft=256)
        p = 20.0 * np.log10(np.abs(z) / np.abs(z).max() + 1e-6)
        a.pcolormesh(t * 1e3, f / 1e3, p, shading="auto", cmap=SEQ_CMAP, vmin=-50, vmax=0)
        a.axhline(lo / 1e3, color=INK2, ls="--", lw=1.0)
        a.axhline(hi / 1e3, color=INK2, ls="--", lw=1.0)
        a.set_xlabel("Time (ms)")
        a.set_title(title, loc="left")
        style_axes(a)
    ax[0].set_ylabel("Frequency (kHz)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_heatmaps(
    s: NDArray[np.complex128],
    ref: NDArray[np.complex128],
    rec: Mapping[str, NDArray[np.complex128]],
    fs_eq: float,
    band: tuple[float, float],
    title: str,
    path: str,
) -> None:
    """Time-frequency magnitude of the input, the reference, each method and the RCP residual."""
    apply_rc()
    lo, hi = band
    fmax = min(fs_eq / 2, 3.0 * hi)
    panels = [("Raw recording", s), ("Bandpass reference", ref)]
    panels += [(m, rec[m]) for m in METHOD_ORDER]
    panels.append(("RCP residual", ref - rec["RCP"]))
    maps = [stft_magnitude(sig, fs_eq, fmax) for _, sig in panels]
    peak = np.max(maps[1][2])
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6), sharex=True, sharey=True, layout="constrained")
    im = None
    for i, (ax, (name, _), (t, f, a)) in enumerate(zip(axes.ravel(), panels, maps, strict=True)):
        db = 20.0 * np.log10(np.maximum(a, 1e-12) / peak)
        im = ax.pcolormesh(
            t * 1e3, f / 1e3, db, shading="auto", cmap=SEQ_CMAP, vmin=-40, vmax=0, rasterized=True
        )
        ax.set_title(f"({chr(97 + i)}) {name}", loc="left")
        if i < 2:
            ax.axhline(lo / 1e3, color=INK2, lw=1.0)
            ax.axhline(hi / 1e3, color=INK2, lw=1.0)
        style_axes(ax)
    for ax in axes[1]:
        ax.set_xlabel("Time (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Frequency (kHz)")
    assert im is not None
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    cb.set_label("Magnitude relative to the reference peak (dB)")
    cb.ax.tick_params(labelsize=11, colors=INK2)
    fig.suptitle(
        f"{title}\nSolid lines in (a) and (b): passband edges at {lo / 1e3:.1f} and {hi / 1e3:.1f} kHz",
        fontsize=13,
    )
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_nmse_order(
    store: Mapping[tuple[float, int], Sequence[Mapping[str, Mapping[object, float]]]],
    sigma: float,
    ks: Sequence[int],
    has_truth: bool,
    main_order: int,
    path: str,
) -> None:
    """NMSE as a function of the number of components for Methods B and C."""
    apply_rc()
    cols = [
        (main_order, "Raw input, filtered reference (Method B)"),
        ("C", "Filtered input, filtered reference (Method C)"),
    ]
    if has_truth:
        cols.append(("TC", "Filtered input, true fundamental"))
    fig, axes = plt.subplots(1, len(cols), figsize=(5.6 * len(cols), 4.8), layout="constrained")
    axes = np.atleast_1d(axes)
    for i, (ax, (key, name)) in enumerate(zip(axes, cols, strict=True)):
        for m in METHOD_ORDER:
            col, mk, ls = METHOD_STYLE[m]
            ys = np.array([[r[m][key] for r in store[(sigma, k)]] for k in ks])
            mean, sd = ys.mean(axis=1), ys.std(axis=1)
            if m == "BP (IST)":
                ax.plot([min(ks), max(ks)], [mean.mean()] * 2, color=col, ls=ls, lw=2.0, label=m)
                continue
            ax.plot(ks, mean, color=col, ls=ls, lw=2.0, marker=mk, ms=7, mec=SURFACE, mew=1.5, label=m)
            if ys.shape[1] > 1:
                ax.fill_between(ks, mean - sd, mean + sd, color=col, alpha=0.10, lw=0)
        ax.set_xticks(list(ks))
        ax.set_xlabel("Number of components K")
        ax.set_title(f"({chr(97 + i)}) {name}", loc="left")
        style_axes(ax, grid=True)
    axes[0].set_ylabel("NMSE (dB), lower is better")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, fontsize=11)
    fig.suptitle(
        f"Reconstruction error as a function of the number of components (atom width $\\sigma$ = {sigma})",
        fontsize=13,
    )
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


__all__ = ["plot_diagnostic", "plot_heatmaps", "plot_nmse_order"]
