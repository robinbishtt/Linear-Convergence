"""Bat echolocation recording: download, loading, segmentation and simulation."""

from __future__ import annotations

import logging
import os
import urllib.request
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy import signal as sps

from rcp.constants import PI, N

LOGGER = logging.getLogger(__name__)

DATA_URL = "https://spib.linse.ufsc.br/data/bio/bat_echo.mat"
DATA_FS = 1.0 / 7e-6  # sampling rate of bat_echo.mat [Hz]

FS_SIM = 400e3  # sampling rate of the simulated call [Hz]
F_START = 62e3  # fundamental frequency at the start of the simulated call [Hz]
F_END = 32e3  # fundamental frequency at the end of the simulated call [Hz]
H_AMP = (1.0, 0.45, 0.2)  # amplitudes of harmonics 1, 2 and 3 of the simulated call


class SimulatedCall(NamedTuple):
    """Simulated bat call."""

    noisy: NDArray[np.float64]
    fundamental: NDArray[np.float64]
    clean: NDArray[np.float64]


def fetch_data(url: str = DATA_URL, path: str = "bat_echo.mat") -> str:
    """Download ``url`` to ``path`` unless the file already exists."""
    if not os.path.exists(path):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
            f.write(r.read())
    return path


def load_signal(path: str, fs_default: float, var: str | None = None) -> tuple[float, NDArray[np.float64]]:
    """Load a mono recording from a ``.wav``, ``.mat`` or text file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        from scipy.io import wavfile

        fs, x = wavfile.read(path)
    elif ext == ".mat":
        from scipy.io import loadmat

        raw = {k: np.squeeze(v) for k, v in loadmat(path).items() if not k.startswith("__")}
        found = {
            k: v for k, v in raw.items() if isinstance(v, np.ndarray) and v.dtype.kind in "fiu" and v.size > 1
        }
        if not found:
            raise ValueError(f"no numeric array found in {path}")
        LOGGER.info("variables in file: %s", ", ".join(f"{k} {v.shape}" for k, v in found.items()))
        key = var if var else max(found, key=lambda k: found[k].size)
        LOGGER.info("using variable: %s", key)
        x, fs = found[key], fs_default
    else:
        x, fs = np.loadtxt(path), fs_default
    x = np.asarray(x, dtype=float)
    if x.ndim > 1:
        x = x[:, 0]
    return float(fs), x - x.mean()


def segment_call(
    x: NDArray[np.float64], fs: float, thr_db: float = -15.0, pad: float = 0.15
) -> tuple[NDArray[np.float64], float]:
    """Cut the call out of a longer recording and resample it to ``N`` samples."""
    env = np.abs(sps.hilbert(x))
    k = max(int(fs * 2e-4), 1)
    env = np.convolve(env, np.ones(k) / k, mode="same")
    thr = env.max() * 10.0 ** (thr_db / 20.0)
    i0 = i1 = int(np.argmax(env))
    while i0 > 0 and env[i0] >= thr:
        i0 -= 1
    while i1 < len(x) - 1 and env[i1] >= thr:
        i1 += 1
    length = i1 - i0
    i0 = max(int(i0 - pad * length), 0)
    i1 = min(int(i1 + pad * length), len(x))
    seg = x[i0:i1]
    return sps.resample(seg, N), fs * N / len(seg)


def prepare_real(x: NDArray[np.float64], fs: float) -> tuple[NDArray[np.float64], float]:
    """Resample a recording to ``N`` samples, segmenting the call if it is long."""
    if len(x) <= 2 * N:
        return sps.resample(x, N), fs * N / len(x)
    return segment_call(x, fs)


def simulate_bat_call(snr_db: float, rng: np.random.Generator) -> SimulatedCall:
    """Hyperbolic-sweep bat call with three harmonics and white Gaussian noise."""
    t = np.arange(N) / FS_SIM
    dur = N / FS_SIM
    a = 1.0 / F_START
    k = (1.0 / F_END - 1.0 / F_START) / dur
    phase = 2 * PI * np.log((a + k * t) / a) / k
    env = sps.windows.tukey(N, 0.6)
    fund = H_AMP[0] * env * np.cos(phase)
    total = sum((h * env * np.cos((i + 1) * phase) for i, h in enumerate(H_AMP)), start=np.zeros(N))
    sigma = np.sqrt(np.mean(total**2) / 10.0 ** (snr_db / 10.0))
    return SimulatedCall(total + sigma * rng.standard_normal(N), fund, total)
