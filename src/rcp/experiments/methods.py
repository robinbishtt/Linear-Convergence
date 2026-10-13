"""The five decompositions run side by side in both experiments."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from rcp.baselines import bp_ista, mp, omp, vmd
from rcp.pursuit import rcp
from rcp.search import Grids

RCP_MAX_ITER = 150  # refinement iterations of RCP
VMD_ALPHA = 500.0  # VMD bandwidth penalty
VMD_TAU = 0.0  # VMD dual step (0 = noise slack)
BP_FRAC = 0.03  # BP (IST) lambda as a fraction of lambda_max
BP_ITERS = 300  # BP (IST) iterations

FIXED_K_METHODS: tuple[str, ...] = ("RCP", "OMP", "MP", "VMD")
METHODS: tuple[str, ...] = ("RCP", "OMP", "MP", "BP (IST)", "VMD")

Signal: TypeAlias = NDArray[np.complex128]


def run_rcp(s: Signal, k: int, grids: Grids, sigma: float) -> Signal:
    """RCP reconstruction with ``k`` atoms."""
    return rcp(s, k, grids.t_rcp, grids.c, grids.f_rcp, sigma=sigma, max_iter=RCP_MAX_ITER).reconstruction


def run_omp(s: Signal, k: int, grids: Grids, sigma: float) -> Signal:
    """OMP reconstruction with ``k`` atoms."""
    return omp(s, k, grids.t_omp, grids.c, grids.f_omp, sigma=sigma)[0]


def run_mp(s: Signal, k: int, grids: Grids, sigma: float) -> Signal:
    """MP reconstruction with ``k`` atoms."""
    return mp(s, k, grids.t_rcp, grids.c, grids.f_rcp, sigma=sigma)[0]


def run_vmd(s: Signal, k: int) -> Signal:
    """VMD reconstruction with ``k`` modes."""
    return vmd(s, k, alpha=VMD_ALPHA, tau=VMD_TAU)[0]


def run_bp(s: Signal, grids: Grids) -> tuple[Signal, NDArray[np.complex128]]:
    """BP (IST) reconstruction and its coefficients; the sparsity is not set by ``K``."""
    lam = BP_FRAC * float(np.max(np.abs(grids.dictionary.conj().T @ s)))
    s_hat, coeffs, *_ = bp_ista(s, grids.dictionary, lam, max_iter=BP_ITERS)
    return s_hat, coeffs


def run_methods(s: Signal, k: int, grids: Grids, sigma: float) -> dict[str, Signal]:
    """All five reconstructions of ``s`` in the order of :data:`METHODS`."""
    return {
        "RCP": run_rcp(s, k, grids, sigma),
        "OMP": run_omp(s, k, grids, sigma),
        "MP": run_mp(s, k, grids, sigma),
        "BP (IST)": run_bp(s, grids)[0],
        "VMD": run_vmd(s, k),
    }
