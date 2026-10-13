"""Short-time Fourier magnitude on a common grid."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import signal as sps


def stft_magnitude(
    sig: NDArray[np.generic], fs: float, fmax: float | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Gaussian-window STFT magnitude of a complex or real signal."""
    f, t, z = sps.stft(
        sig,
        fs=fs,
        window=("gaussian", 8),
        nperseg=64,
        noverlap=60,
        nfft=512,
        return_onesided=False,
    )
    keep = f >= 0
    if fmax is not None:
        keep &= f <= fmax
    order = np.argsort(f[keep])
    return t, f[keep][order], np.abs(z[keep][order])
