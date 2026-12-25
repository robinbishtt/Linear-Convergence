"""Basis pursuit by iterative soft thresholding over a chirplet dictionary."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rcp.atoms import chirplet_atom
from rcp.constants import FS, SIGMA, N


def soft_threshold(z: NDArray[np.complex128], thr: float) -> NDArray[np.complex128]:
    """Complex soft-thresholding operator (proximal map of ``thr * |z|``)."""
    az = np.abs(z)
    return np.where(az > thr, (1.0 - thr / np.maximum(az, 1e-300)) * z, 0.0)


def build_dictionary(
    t_grid: ArrayLike, c_grid: ArrayLike, f_bins: ArrayLike, sigma: float = SIGMA
) -> NDArray[np.complex64]:
    """Dictionary whose columns are all chirplets on the product grid (complex64)."""
    cols = []
    for t0 in np.asarray(t_grid, float):
        for c in np.asarray(c_grid, float):
            for fb in np.asarray(f_bins):
                cols.append(chirplet_atom(t0, fb * FS / N, c, sigma).astype(np.complex64))
    return np.column_stack(cols)


def bp_ista(
    s: NDArray[np.complex128],
    dictionary: NDArray[np.complex64],
    lam: float,
    max_iter: int = 200,
    lipschitz: float | None = None,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.float64], float, NDArray[np.float64]]:
    """Solve ``min 0.5 ||s - D a||^2 + lam ||a||_1`` by ISTA."""
    m = dictionary.shape[1]
    if lipschitz is None:
        x = np.asarray(np.random.default_rng(0).standard_normal(m), dtype=np.complex64)
        for _ in range(30):
            w = dictionary.conj().T @ (dictionary @ x)
            nrm = np.linalg.norm(w)
            if nrm > 0:
                x = w / nrm
        lipschitz = float(np.real(np.vdot(x, dictionary.conj().T @ (dictionary @ x)))) * 1.02
    a: NDArray[np.complex128] = np.zeros(m, dtype=np.complex128)
    hist, hist_obj = [], []
    for _ in range(max_iter):
        r = s - dictionary @ a
        a = soft_threshold(a + (dictionary.conj().T @ r) / lipschitz, lam / lipschitz)
        df = 0.5 * float(np.vdot(r, r).real if np.iscomplexobj(r) else r @ r)
        hist.append(df)
        hist_obj.append(df + lam * float(np.abs(a).sum()))
    s_hat = (dictionary @ a).astype(np.complex128)
    return s_hat, a, np.array(hist), lipschitz, np.array(hist_obj)
