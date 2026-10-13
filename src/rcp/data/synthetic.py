"""Synthetic signal families of the stress test."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import signal as sps

from rcp.constants import PI, TVEC, N
from rcp.data.bat import simulate_bat_call

FAMILIES: tuple[str, ...] = (
    "linear chirp",
    "crossing chirps",
    "bat sweep + harmonics",
    "stationary tones",
    "sinusoidal FM",
    "short bursts",
    "bat fundamental, prefiltered",
)
BAT_FAMILIES: tuple[int, ...] = (2, 6)  # families sampled at the simulated bat rate
PREFILTERED_FAMILY = 6  # target is the fundamental of a bandpass-filtered input

_NEAR_NOISELESS_DB = 300.0


def unit_rng(family: int, snr_db: int, trial: int) -> np.random.Generator:
    """Generator that seeds one (family, SNR, trial) cell of the stress test."""
    return np.random.default_rng(1000 * family + 100 * snr_db + trial)


def make_clean(
    family: int, rng: np.random.Generator
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Noise-free signal of a family."""
    t = TVEC
    env = sps.windows.tukey(N, 0.4)
    if family == 0:
        return env * np.cos(2 * PI * (40.0 * t + 0.5 * 100.0 * t**2)), None
    if family == 1:
        p1 = 2 * PI * (30.0 * t + 0.5 * 120.0 * t**2)
        p2 = 2 * PI * (150.0 * t - 0.5 * 100.0 * t**2)
        return env * (np.cos(p1) + 0.8 * np.cos(p2)), None
    if family == 2:
        call = simulate_bat_call(_NEAR_NOISELESS_DB, rng)
        return call.clean, None
    if family == 3:
        tones = (
            np.cos(2 * PI * 35 * t)
            + 0.7 * np.cos(2 * PI * 90 * t + 1.0)
            + 0.5 * np.cos(2 * PI * 150 * t + 2.0)
        )
        return env * tones, None
    if family == 4:
        return env * np.cos(2 * PI * 90.0 * t - 20.0 * np.cos(4 * PI * t)), None
    if family == 5:
        x = np.zeros(N)
        for _ in range(5):
            tc = rng.uniform(0.1, 0.9)
            fc = rng.uniform(40.0, 200.0)
            x += np.exp(-0.5 * ((t - tc) / 0.012) ** 2) * np.cos(2 * PI * fc * t + rng.uniform(0, 2 * PI))
        return x, None
    if family == 6:
        call = simulate_bat_call(_NEAR_NOISELESS_DB, rng)
        return call.clean, call.fundamental
    raise ValueError(f"unknown family {family}")


def add_noise(clean: NDArray[np.float64], snr_db: float, rng: np.random.Generator) -> NDArray[np.float64]:
    """Add white Gaussian noise so that the SNR with respect to ``clean`` is ``snr_db``."""
    power = np.mean(clean**2)
    return clean + np.sqrt(power / 10.0 ** (snr_db / 10.0)) * rng.standard_normal(len(clean))
