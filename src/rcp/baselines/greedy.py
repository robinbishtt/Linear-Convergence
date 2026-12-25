"""Matching pursuit and orthogonal matching pursuit over the chirplet dictionary."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rcp.atoms import ComplexArray, build_atoms, chirplet_atom
from rcp.constants import SIGMA
from rcp.search import grid_search_atom


def omp(
    s: ComplexArray,
    k: int,
    t_grid: ArrayLike,
    c_grid: ArrayLike,
    f_bins: ArrayLike,
    sigma: float = SIGMA,
) -> tuple[ComplexArray, NDArray[np.float64], ComplexArray, list[float]]:
    """Orthogonal matching pursuit with ``k`` grid-search atoms."""
    sel: list[tuple[float, float, float]] = []
    r = s.copy()
    hist: list[float] = []
    for _ in range(k):
        t0, f0, c, _ = grid_search_atom(r, t_grid, c_grid, f_bins, sigma, zoom=False)
        sel.append((t0, f0, c))
        atoms = build_atoms(np.array(sel), sigma)
        gram = atoms.conj().T @ atoms
        alpha = np.linalg.solve(gram + 1e-8 * np.eye(len(sel)), atoms.conj().T @ s)
        r = s - atoms @ alpha
        hist.append(float(0.5 * np.vdot(r, r).real))
    return (
        np.asarray(atoms @ alpha, dtype=np.complex128),
        np.asarray(sel, dtype=np.float64),
        np.asarray(alpha, dtype=np.complex128),
        hist,
    )


def mp(
    s: ComplexArray,
    k: int,
    t_grid: ArrayLike,
    c_grid: ArrayLike,
    f_bins: ArrayLike,
    sigma: float = SIGMA,
) -> tuple[ComplexArray, list[ComplexArray], ComplexArray, list[float]]:
    """Matching pursuit with ``k`` grid-search atoms."""
    r = s.copy()
    atoms: list[ComplexArray] = []
    amps: list[complex] = []
    hist: list[float] = []
    for _ in range(k):
        t0, f0, c, _ = grid_search_atom(r, t_grid, c_grid, f_bins, sigma, zoom=False)
        u = chirplet_atom(t0, f0, c, sigma)
        ak = complex(u.conj() @ r)
        atoms.append(u)
        amps.append(ak)
        r = r - ak * u
        hist.append(float(0.5 * np.vdot(r, r).real))
    s_hat = np.array(atoms).T @ np.array(amps) if atoms else np.zeros_like(s)
    return (
        np.asarray(s_hat, dtype=np.complex128),
        atoms,
        np.asarray(amps, dtype=np.complex128),
        hist,
    )
