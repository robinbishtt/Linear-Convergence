"""Huber surrogate of the complex modulus used as sparsity penalty."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rcp.constants import DELTA


def huber_value(z: ArrayLike, delta: float = DELTA) -> NDArray[np.float64]:
    """Elementwise Huber function of ``|z|`` with transition point ``delta``."""
    a = np.abs(z)
    return np.where(a <= delta, 0.5 * a**2 / delta, a - 0.5 * delta)


def huber_grad(z: ArrayLike, delta: float = DELTA) -> NDArray[np.complex128]:
    """Wirtinger-style gradient of :func:`huber_value` with respect to ``z``."""
    z = np.asarray(z)
    a = np.abs(z)
    return np.where(a <= delta, z / delta, z / np.maximum(a, 1e-300))
