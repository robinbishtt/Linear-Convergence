"""Coarse FFT-based grid search with local zoom for a single chirplet."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rcp.atoms import ComplexArray
from rcp.constants import FS, PI, SIGMA, TVEC, N, T


def f_bins_from_range(fmin: float, fmax: float, n_points: int) -> NDArray[np.int64]:
    """Distinct FFT bin indices covering ``[fmin, fmax]`` Hz."""
    return np.unique(np.round(np.linspace(fmin, fmax, n_points) * N / FS).astype(int))


def grid_search_atom(
    r: ComplexArray,
    t_grid: ArrayLike,
    c_grid: ArrayLike,
    f_bins: ArrayLike,
    sigma: float = SIGMA,
    zoom: bool = True,
) -> tuple[float, float, float, float]:
    """Chirplet parameters with the largest correlation to the residual ``r``."""
    t_grid = np.asarray(t_grid, dtype=float)
    f_bins = np.asarray(f_bins, dtype=int)
    c_arr = np.asarray(c_grid, dtype=float)
    chirp = np.exp(-1j * PI * c_arr[:, None] * TVEC[None, :] ** 2)
    best, bt, bf, bc = -np.inf, t_grid[len(t_grid) // 2], FS / 8, c_arr[len(c_arr) // 2]
    for t0 in t_grid:
        tau = TVEC - t0
        g = np.exp(-0.5 * (tau / sigma) ** 2)
        ng = np.linalg.norm(g)
        spec = np.fft.fft((r * g)[None, :] * chirp, axis=1)
        sc = np.abs(spec[:, f_bins]) / ng
        i = int(np.argmax(sc))
        if sc.flat[i] > best:
            ci, fi = np.unravel_index(i, sc.shape)
            best, bt, bf, bc = sc.flat[i], t0, f_bins[fi] * FS / N, c_arr[ci]

    if zoom:
        dt = t_grid[1] - t_grid[0] if len(t_grid) > 1 else 0.02
        df = FS / N
        dc = c_arr[1] - c_arr[0] if len(c_arr) > 1 else 10.0
        ht, hc = dt, dc
        hf = max(2.0 * df, abs(bt) * hc)
        for _ in range(2):
            cand_t = np.linspace(bt - ht, bt + ht, 7)
            cand_f = np.linspace(bf - hf, bf + hf, 9)
            cand_c = np.linspace(bc - hc, bc + hc, 9)
            for t0 in cand_t:
                tau = TVEC - t0
                env = np.exp(-0.5 * (tau / sigma) ** 2)
                ngb = np.linalg.norm(env)
                rg = r * env
                for c in cand_c:
                    base = rg * np.exp(-1j * PI * c * TVEC**2)
                    for f0 in cand_f:
                        sc_loc = abs(np.sum(base * np.exp(-2j * PI * f0 * TVEC))) / ngb
                        if sc_loc > best:
                            best, bt, bf, bc = sc_loc, t0, f0, c
            ht, hf, hc = ht / 6.0, hf / 6.0, hc / 4.0
    return float(bt), float(bf), float(bc), float(best)


@dataclass(frozen=True)
class GridSpec:
    """Sizes and ranges of the search grids shared by all dictionary methods."""

    n_t_rcp: int = 50  # envelope centres for RCP and MP
    n_f_rcp: int = 100  # carrier frequencies for RCP and MP
    n_t_omp: int = 100  # envelope centres for OMP
    n_c: int = 20  # chirp rates for RCP, MP and OMP
    c_max: float = 200.0  # chirp-rate range is [-c_max, c_max] [Hz/s]
    dict_n_t: int = 16  # envelope centres of the BP dictionary
    dict_n_c: int = 7  # chirp rates of the BP dictionary
    dict_df_bins: int = 4  # frequency-bin stride of the BP dictionary


@dataclass(frozen=True)
class Grids:
    """Search grids and the BP dictionary for one atom width."""

    t_rcp: NDArray[np.float64]
    f_rcp: NDArray[np.int64]
    t_omp: NDArray[np.float64]
    f_omp: NDArray[np.int64]
    c: NDArray[np.float64]
    dictionary: NDArray[np.complex64] = field(repr=False)

    @classmethod
    def build(cls, sigma: float = SIGMA, spec: GridSpec | None = None) -> Grids:
        """Construct the grids for atom width ``sigma``."""
        from rcp.baselines.bp import build_dictionary

        spec = spec or GridSpec()
        c = np.linspace(-spec.c_max, spec.c_max, spec.n_c, dtype=np.float64)
        return cls(
            t_rcp=np.linspace(0.03 * T, 0.97 * T, spec.n_t_rcp, dtype=np.float64),
            f_rcp=f_bins_from_range(4.0, 252.0, spec.n_f_rcp),
            t_omp=np.linspace(0.02 * T, 0.98 * T, spec.n_t_omp, dtype=np.float64),
            f_omp=np.arange(4, 253),
            c=c,
            dictionary=build_dictionary(
                np.linspace(0.04 * T, 0.96 * T, spec.dict_n_t),
                np.linspace(-spec.c_max, spec.c_max, spec.dict_n_c),
                np.arange(4, 252, spec.dict_df_bins),
                sigma,
            ),
        )
