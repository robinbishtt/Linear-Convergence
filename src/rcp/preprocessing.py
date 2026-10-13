"""Analytic-signal conversion, passband estimation and zero-phase filtering."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import signal as sps


def analytic_unit(x: NDArray[np.float64]) -> tuple[NDArray[np.complex128], float]:
    """Analytic signal of ``x`` scaled to unit Euclidean norm."""
    scale = float(np.linalg.norm(sps.hilbert(x)))
    return sps.hilbert(x / scale), scale


def estimate_fundamental_band(
    x: NDArray[np.float64],
    fs: float,
    floor_db: float = -12.0,
    lo_margin: float = 0.85,
    hi_margin: float = 1.12,
) -> tuple[float, float]:
    """Passband of the strongest spectrogram ridge."""
    nper = 64
    f, _, z = sps.stft(x, fs=fs, nperseg=nper, noverlap=nper - 4, nfft=512)
    p = np.abs(z)
    ridge = f[np.argmax(p, axis=0)]
    r = ridge[p.max(axis=0) >= p.max() * 10.0 ** (floor_db / 20.0)]
    lo = lo_margin * np.percentile(r, 2)
    hi = min(hi_margin * np.percentile(r, 98), 0.95 * fs / 2)
    return float(lo), float(hi)


def zero_phase_bandpass(
    x: NDArray[np.float64], fs: float, lo: float, hi: float, order: int
) -> NDArray[np.float64]:
    """Butterworth bandpass applied forward and backward (zero phase)."""
    sos = sps.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)
