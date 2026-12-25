"""Gram-corrected least-squares projector and the profiled objective."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rcp.atoms import build_atoms
from rcp.constants import DELTA, LAM, RHO, SIGMA
from rcp.losses import huber_value


def solve_amplitudes(
    atoms: NDArray[np.complex128],
    s: NDArray[np.complex128],
    rho: float = RHO,
    lam: float = LAM,
    delta: float = DELTA,
    n_inner: int = 8,
) -> NDArray[np.complex128]:
    """Amplitudes minimising the ridge-regularised, Huber-penalised data fit."""
    k = atoms.shape[1]
    gram = atoms.conj().T @ atoms
    rhs = atoms.conj().T @ s
    alpha = np.linalg.solve(gram + rho * np.eye(k), rhs)
    if lam > 0.0 and n_inner > 0:
        for _ in range(n_inner):
            a_mag = np.abs(alpha)
            w = lam / np.where(a_mag <= delta, delta, a_mag)
            alpha_new = np.linalg.solve(gram + np.diag(w) + rho * np.eye(k), rhs)
            if np.max(np.abs(alpha_new - alpha)) < 1e-13 * (1.0 + np.max(np.abs(alpha))):
                alpha = alpha_new
                break
            alpha = alpha_new
    return np.asarray(alpha, dtype=np.complex128)


def profile_objective(
    s: NDArray[np.complex128],
    theta: ArrayLike,
    sigma: float = SIGMA,
    rho: float = RHO,
    lam: float = LAM,
    delta: float = DELTA,
) -> tuple[float, NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128], float]:
    """Objective of the nonlinear parameters after profiling out the amplitudes."""
    atoms = build_atoms(theta, sigma)
    alpha = solve_amplitudes(atoms, s, rho, lam, delta)
    r = s - atoms @ alpha
    f_df = 0.5 * np.vdot(r, r).real
    f = f_df + 0.5 * rho * np.vdot(alpha, alpha).real + lam * np.sum(huber_value(alpha, delta))
    return float(f), atoms, alpha, r, float(f_df)
