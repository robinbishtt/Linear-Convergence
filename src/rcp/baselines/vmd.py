"""Variational mode decomposition (ADMM) with a divergence guard for noisy input."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from rcp.constants import PI


def vmd(
    f: NDArray[np.float64] | NDArray[np.complex128],
    k: int,
    alpha: float = 500.0,
    tau: float = 0.3,
    tol: float = 1e-7,
    max_iter: int = 500,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Decompose ``f`` into ``k`` band-limited modes."""
    n = len(f)
    omega = 2 * PI * np.fft.fftfreq(n)
    spec = np.fft.fft(f)
    pos = omega >= 0
    mag = np.abs(spec)
    mag[pos] = mag[pos] / max(mag[pos].max(), 1e-300)
    band = omega[pos & (mag > 0.05)]
    lo, hi = (np.min(band), np.max(band)) if band.size else (0.1 * PI, 0.9 * PI)
    centers0 = np.linspace(lo, hi, k + 2)[1:-1]
    best = None
    best_res = np.inf
    for _ in range(3):
        u, _ = _vmd_admm(spec, omega, pos, centers0, k, alpha, tau, tol, max_iter)
        sh = np.fft.ifft(np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0).sum(axis=0))
        res = float(np.linalg.norm(np.fft.ifft(spec) - sh))
        if (
            np.isfinite(res)
            and res < best_res
            and np.linalg.norm(sh) < 2.0 * np.linalg.norm(np.fft.ifft(spec))
        ):
            best, best_res = u, res
            break
        alpha *= 4.0
    if best is None:
        best = np.zeros((k, n), dtype=np.complex128)
    clean = np.nan_to_num(best, nan=0.0, posinf=0.0, neginf=0.0)
    return np.fft.ifft(clean.sum(axis=0)), np.fft.ifft(clean, axis=1)


def _vmd_admm(spec, omega, pos, centers, k, alpha, tau, tol, max_iter):
    n = len(spec)
    centers = centers.copy()
    u = np.zeros((k, n), dtype=np.complex128)
    lam = np.zeros(n, dtype=np.complex128)
    u_last = u.copy()
    fmax = float(np.abs(spec).max())
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_iter):
            u_old = u.copy()
            sum_u = u.sum(axis=0)
            for j in range(k):
                u[j] = (spec - (sum_u - u[j]) + lam / 2.0) / (1.0 + alpha * (omega - centers[j]) ** 2)
                w = np.abs(u[j][pos]) ** 2
                sw = w.sum()
                if np.isfinite(sw) and sw > 1e-300:
                    centers[j] = float((omega[pos] * w).sum() / sw)
            sum_u = u.sum(axis=0)
            lam += tau * (spec - sum_u)
            m_lam = np.abs(lam)
            lam = lam * np.minimum(1.0, (10.0 * fmax) / np.maximum(m_lam, 1e-300))
            m_u = float(np.abs(u).max())
            if m_u > 20.0 * fmax:
                u *= (20.0 * fmax) / m_u
            if not np.all(np.isfinite(u)):
                u = u_last
                break
            u_last = u.copy()
            num = np.sum(np.abs(u - u_old) ** 2)
            den = np.sum(np.abs(u_old) ** 2) + 1e-300
            if num / den < tol:
                break
    return u, lam
