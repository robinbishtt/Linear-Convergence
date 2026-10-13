"""Recordings and synthetic signals."""

from rcp.data.bat import (
    DATA_FS,
    DATA_URL,
    FS_SIM,
    SimulatedCall,
    fetch_data,
    load_signal,
    prepare_real,
    segment_call,
    simulate_bat_call,
)
from rcp.data.synthetic import FAMILIES, add_noise, make_clean, unit_rng

__all__ = [
    "DATA_FS",
    "DATA_URL",
    "FAMILIES",
    "FS_SIM",
    "SimulatedCall",
    "add_noise",
    "fetch_data",
    "load_signal",
    "make_clean",
    "prepare_real",
    "segment_call",
    "simulate_bat_call",
    "unit_rng",
]
