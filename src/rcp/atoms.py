"""Gaussian chirplet atoms and their Jacobians."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rcp.constants import PI, SIGMA, TVEC, N

ComplexArray: TypeAlias = NDArray[np.complex128]


def chirplet_atom(t0: float, f0: float, c: float, sigma: float = SIGMA) -> ComplexArray:
    """Unit-norm chirplet with a Gaussian envelope and absolute-phase chirp."""
    tau = TVEC - t0
    v = np.exp(-0.5 * (tau / sigma) ** 2) * np.exp(1j * (2 * PI * f0 * TVEC + PI * c * TVEC**2))
    return v / np.linalg.norm(v)


def atom_and_jacobian(
    t0: float, f0: float, c: float, sigma: float = SIGMA
) -> tuple[ComplexArray, ComplexArray]:
    """Unit-norm chirplet and its Jacobian with respect to ``(t0, f0, c)``."""
    tau = TVEC - t0
    env = np.exp(-0.5 * (tau / sigma) ** 2)
    v = env * np.exp(1j * (2 * PI * f0 * TVEC + PI * c * TVEC**2))
    nv = np.linalg.norm(v)
    u = v / nv

    dv = np.empty((N, 3), dtype=np.complex128)
    dv[:, 0] = v * (tau / sigma**2)
    dv[:, 1] = v * (2j * PI * TVEC)
    dv[:, 2] = v * (1j * PI * TVEC**2)

    corr = np.real(u.conj() @ dv)
    jac = (dv - np.outer(u, corr)) / nv
    return u, jac


def build_atoms(theta: ArrayLike, sigma: float = SIGMA) -> ComplexArray:
    """Stack the atoms of the parameter rows ``theta[k] = (t0, f0, c)`` as columns."""
    return np.column_stack([chirplet_atom(th[0], th[1], th[2], sigma) for th in np.asarray(theta, float)])
