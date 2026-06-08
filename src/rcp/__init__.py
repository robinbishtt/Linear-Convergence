"""RCP core module: Riemannian Chirplet Pursuit algorithm."""

from .manifold import (
    StiefelManifold,
    polar_retraction,
    exponential_map,
    riemannian_gradient,
)
from .algorithm import RCPAlgorithm, rcp_decompose
from .baselines import (
    matching_pursuit,
    orthogonal_matching_pursuit,
    basis_pursuit_ist,
    chirplet_transform,
    vmd_decompose,
)

__all__ = [
    "StiefelManifold",
    "polar_retraction",
    "exponential_map",
    "riemannian_gradient",
    "RCPAlgorithm",
    "rcp_decompose",
    "matching_pursuit",
    "orthogonal_matching_pursuit",
    "basis_pursuit_ist",
    "chirplet_transform",
    "vmd_decompose",
]
