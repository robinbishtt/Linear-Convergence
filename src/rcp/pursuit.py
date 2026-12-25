"""Riemannian Chirplet Pursuit: greedy initialisation, joint refinement, replacement."""

from __future__ import annotations

from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rcp.atoms import ComplexArray, atom_and_jacobian, build_atoms
from rcp.constants import C_BND, DELTA, F_BND, LAM, RHO, SIGMA, T_BND, N
from rcp.projection import profile_objective, solve_amplitudes
from rcp.search import grid_search_atom

Mode = Literal["gn", "rgd"]


class PursuitResult(NamedTuple):
    """Output of :func:`rcp`."""

    reconstruction: ComplexArray
    theta: NDArray[np.float64]
    alpha: ComplexArray
    objective: NDArray[np.float64]
    data_fit: NDArray[np.float64]


def _clip_theta(th: NDArray[np.float64], cb: NDArray[np.float64]) -> NDArray[np.float64]:
    th[:, 0] = np.clip(th[:, 0], *T_BND)
    th[:, 1] = np.clip(th[:, 1], *F_BND)
    th[:, 2] = np.clip(th[:, 2], cb[:, 0], cb[:, 1])
    return th


def _refine(
    s: ComplexArray,
    theta: NDArray[np.float64],
    sigma: float,
    max_iter: int,
    tol: float,
    rho: float,
    lam: float,
    delta: float,
    cb: NDArray[np.float64],
    mode: Mode,
):
    k_atoms = theta.shape[0]
    f, atoms, alpha, r, f_df = profile_objective(s, theta, sigma, rho, lam, delta)
    hist_f, hist_df = [f], [f_df]
    mu_lm = 1e-3

    for _ in range(max_iter):
        jc = np.empty((N, 3 * k_atoms), dtype=np.complex128)
        for k in range(k_atoms):
            _, jk = atom_and_jacobian(theta[k, 0], theta[k, 1], theta[k, 2], sigma)
            jc[:, 3 * k : 3 * k + 3] = alpha[k] * jk
        gv = -np.real(jc.conj().T @ r)

        if mode == "gn":
            hess = np.real(jc.conj().T @ jc)
            d_h = np.diag(hess).copy()
            d_h[d_h <= 0] = 1.0
            accepted = False
            for _ls in range(12):
                a_mat = hess + mu_lm * np.diag(d_h) + 1e-12 * np.eye(3 * k_atoms)
                try:
                    step = np.linalg.solve(a_mat, -gv)
                except np.linalg.LinAlgError:
                    mu_lm *= 10.0
                    continue
                th_try = _clip_theta(theta + step.reshape(k_atoms, 3).copy(), cb)
                f_try, u_t, a_t, r_t, df_t = profile_objective(s, th_try, sigma, rho, lam, delta)
                if f_try < f:
                    accepted = True
                    break
                mu_lm *= 5.0
            if not accepted:
                break
            dec = f - f_try
            mu_lm = max(mu_lm / 3.0, 1e-12)
        else:
            grads = np.zeros((k_atoms, 3))
            metric_norm = 0.0
            for k in range(k_atoms):
                u, jk = atom_and_jacobian(theta[k, 0], theta[k, 1], theta[k, 2], sigma)
                g = -np.conj(alpha[k]) * r
                pg = g - u * np.real(u.conj() @ g)
                raw = np.real(jk.conj().T @ pg)
                gk = np.real(jk.conj().T @ jk)
                gk += (1e-12 * np.trace(gk) / 3.0) * np.eye(3)
                grads[k] = np.linalg.solve(gk, raw)
                metric_norm += grads[k] @ (gk @ grads[k])
            if metric_norm < 1e-24:
                break
            eta, accepted = 1.0, False
            for _ls in range(30):
                th_try = _clip_theta(theta - eta * grads, cb)
                f_try, u_t, a_t, r_t, df_t = profile_objective(s, th_try, sigma, rho, lam, delta)
                if f_try <= f - 1e-4 * eta * metric_norm:
                    accepted = True
                    break
                eta *= 0.5
            if not accepted:
                break
            dec = f - f_try

        theta, f, atoms, alpha, r, f_df = th_try, f_try, u_t, a_t, r_t, df_t
        hist_f.append(f)
        hist_df.append(f_df)
        if tol > 0 and dec < tol * max(1.0, abs(f)):
            break
    return theta, f, atoms, alpha, r, hist_f, hist_df


def chirp_rate_curvature(
    s: ComplexArray,
    theta: ArrayLike,
    sigma: float = SIGMA,
    rho: float = RHO,
    lam: float = LAM,
    delta: float = DELTA,
) -> NDArray[np.float64]:
    """Schur-complement curvature of the objective along each chirp-rate coordinate."""
    theta = np.asarray(theta, float)
    k_atoms = theta.shape[0]
    _, _, alpha, _, _ = profile_objective(s, theta, sigma, rho, lam, delta)
    jc = np.empty((N, 3 * k_atoms), dtype=np.complex128)
    for k in range(k_atoms):
        _, jk = atom_and_jacobian(theta[k, 0], theta[k, 1], theta[k, 2], sigma)
        jc[:, 3 * k : 3 * k + 3] = alpha[k] * jk
    hess = np.real(jc.conj().T @ jc)
    ic = np.arange(2, 3 * k_atoms, 3)
    itf = np.setdiff1d(np.arange(3 * k_atoms), ic)
    h_tf = hess[np.ix_(itf, itf)]
    h_tf += 1e-9 * np.trace(h_tf) / len(itf) * np.eye(len(itf))
    h_s = hess[np.ix_(ic, ic)] - hess[np.ix_(ic, itf)] @ np.linalg.solve(h_tf, hess[np.ix_(itf, ic)])
    return np.maximum(np.diag(h_s), 1e-12)


def rcp(
    s: ComplexArray,
    k: int,
    t_grid: ArrayLike,
    c_grid: ArrayLike,
    f_bins: ArrayLike,
    sigma: float = SIGMA,
    max_iter: int = 120,
    tol: float = 1e-8,
    rho: float = RHO,
    lam: float = LAM,
    delta: float = DELTA,
    c_bounds: ArrayLike | None = None,
    record: bool = False,
    mode: Mode = "gn",
    n_replace: int = 1,
    theta_init: ArrayLike | None = None,
) -> PursuitResult:
    """Decompose ``s`` into ``k`` chirplets."""
    if len(s) != N:
        raise ValueError(f"signal must have {N} samples, got {len(s)}")
    if k < 1:
        raise ValueError("k must be at least 1")

    if theta_init is None:
        theta = np.zeros((k, 3))
        r = s.copy()
        for j in range(k):
            t0, f0, c, _ = grid_search_atom(r, t_grid, c_grid, f_bins, sigma)
            theta[j] = (t0, f0, c)
            atoms = build_atoms(theta[: j + 1], sigma)
            alpha = solve_amplitudes(atoms, s, rho, lam, delta)
            r = s - atoms @ alpha
    else:
        initial = np.asarray(theta_init, dtype=float)
        if initial.shape != (k, 3):
            raise ValueError(f"theta_init must have shape {(k, 3)}, got {initial.shape}")
        theta = np.zeros((k, 3))
        np.copyto(theta, initial)
        atoms = build_atoms(theta, sigma)
        alpha = solve_amplitudes(atoms, s, rho, lam, delta)
        r = s - atoms @ alpha

    cb = np.tile(np.array(C_BND), (k, 1)) if c_bounds is None else np.asarray(c_bounds, float)
    theta, f, atoms, alpha, r, hist_f, hist_df = _refine(
        s, theta, sigma, max_iter, tol, rho, lam, delta, cb, mode
    )

    for _ in range(n_replace if k > 1 else 0):
        improved = False
        for j in range(k):
            idx = [i for i in range(k) if i != j]
            u_ex = build_atoms(theta[idx], sigma)
            a_ex = solve_amplitudes(u_ex, s, rho, lam, delta)
            r_ex = s - u_ex @ a_ex
            t0, f0, c, _ = grid_search_atom(r_ex, t_grid, c_grid, f_bins, sigma)
            theta_try = theta.copy()
            theta_try[j] = (t0, f0, c)
            f_try, u_t, a_t, r_t, df_t = profile_objective(s, theta_try, sigma, rho, lam, delta)
            if f_try < f:
                theta, f, atoms, alpha, r = theta_try, f_try, u_t, a_t, r_t
                hist_f.append(f)
                hist_df.append(df_t)
                improved = True
        if not improved:
            break
        theta, f, atoms, alpha, r, h2, hd2 = _refine(
            s, theta, sigma, max(40, max_iter // 3), tol, rho, lam, delta, cb, mode
        )
        hist_f.extend(h2[1:])
        hist_df.extend(hd2[1:])

    s_hat = atoms @ alpha
    if record:
        return PursuitResult(s_hat, theta, alpha, np.array(hist_f), np.array(hist_df))
    return PursuitResult(
        s_hat, theta, alpha, np.array([hist_f[0], hist_f[-1]]), np.array([hist_df[0], hist_df[-1]])
    )
