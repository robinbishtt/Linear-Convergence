"""Riemannian Chirplet Pursuit (RCP) and the baselines it is compared with."""

from rcp.atoms import atom_and_jacobian, build_atoms, chirplet_atom
from rcp.baselines import bp_ista, mp, omp, vmd
from rcp.metrics import nmse_db
from rcp.pursuit import PursuitResult, chirp_rate_curvature, rcp
from rcp.search import Grids, GridSpec

__version__ = "1.0.0"

__all__ = [
    "GridSpec",
    "Grids",
    "PursuitResult",
    "atom_and_jacobian",
    "bp_ista",
    "build_atoms",
    "chirp_rate_curvature",
    "chirplet_atom",
    "mp",
    "nmse_db",
    "omp",
    "rcp",
    "vmd",
]
