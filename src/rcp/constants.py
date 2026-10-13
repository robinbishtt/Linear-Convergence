"""Conventions of the normalised analysis domain."""

from __future__ import annotations

import numpy as np

PI: float = float(np.pi)

FS: float = 512.0  # sampling rate of the normalised domain [Hz]
N: int = 512  # samples per analysed signal
T: float = N / FS  # duration of the normalised domain [s]

SIGMA: float = 0.05  # default Gaussian atom std-dev [s]
RHO: float = 1e-3  # ridge weight of the least-squares projector
LAM: float = 1e-3  # weight of the Huber sparsity term
DELTA: float = 1e-2  # Huber transition point
SEED: int = 7  # master seed of the experiments

TVEC: np.ndarray = np.arange(N) / FS  # time axis [s]
TVEC.setflags(write=False)

T_BND: tuple[float, float] = (0.02 * T, 0.98 * T)  # atom centre bounds [s]
F_BND: tuple[float, float] = (4.0, FS / 2 - 4.0)  # atom frequency bounds [Hz]
C_BND: tuple[float, float] = (-FS / T, FS / T)  # chirp-rate bounds [Hz/s]
