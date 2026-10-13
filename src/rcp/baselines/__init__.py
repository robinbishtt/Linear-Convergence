"""Baseline decompositions compared against RCP."""

from rcp.baselines.bp import bp_ista, build_dictionary, soft_threshold
from rcp.baselines.greedy import mp, omp
from rcp.baselines.vmd import vmd

__all__ = ["bp_ista", "build_dictionary", "mp", "omp", "soft_threshold", "vmd"]
