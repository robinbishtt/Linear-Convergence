"""Error metrics."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def nmse_db(reference: NDArray[np.generic], estimate: NDArray[np.generic]) -> float:
    """Normalised mean squared error in dB, ``10 log10(||ref - est||^2 / ||ref||^2)``."""
    err = float(np.linalg.norm(reference - estimate) ** 2)
    if err == 0.0:
        return float("-inf")
    return float(10.0 * np.log10(err / np.linalg.norm(reference) ** 2))
