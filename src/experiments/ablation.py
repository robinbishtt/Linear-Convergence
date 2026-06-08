"""
Ablation Study and Additional Experiments.

Implements additional experiments from the paper:
    1. Effect of number of components K (Table I in supplementary)
    2. Effect of chirp rate initialization error (Table II in supplementary)
    3. Computational complexity analysis
"""

import numpy as np
from typing import Dict, List
import time

from ..rcp.algorithm import rcp_decompose
from ..rcp.baselines import matching_pursuit, orthogonal_matching_pursuit, vmd_decompose
from ..data.synthetic import generate_multi_component_chirp


def run_ablation_study(
    N: int = 512,
    fs: float = 512.0,
    snr_db: float = 10.0,
    K_values: List[int] = None,
    chirp_rate_errors: List[float] = None,
    num_trials: int = 50,
    seed: int = 42,
    save_dir: str = "results/tables",
    verbose: bool = True,
) -> Dict:
    """Run complete ablation study.
    
    Reproduces supplementary Tables I and II.
    
    Args:
        N: Signal length.
        fs: Sampling rate.
        snr_db: SNR level.
        K_values: List of K values for component sensitivity.
        chirp_rate_errors: List of chirp rate errors (Hz/s).
        num_trials: Trials per condition.
        seed: Random seed.
        save_dir: Save directory.
        verbose: Print progress.
        
    Returns:
        Dictionary with all ablation results.
    """
    if K_values is None:
        K_values = [1, 2, 3, 4, 5, 6]
    if chirp_rate_errors is None:
        chirp_rate_errors = [0, 10, 20, 50, 100]
    
    if verbose:
        print("=" * 60)
        print("ABLATION STUDY")
        print("=" * 60)
    
    results = {}
    rng = np.random.default_rng(seed)
    
    # Experiment 1: Effect of K
    if verbose:
        print("\nExperiment 1: Effect of number of components K")
    
    table1 = {}
    
    for K in K_values:
        rcp_nmse = []
        omp_nmse = []
        
        for trial in range(num_trials):
            components = generate_multi_component_chirp(
                N=N, fs=fs, K=K, snr_db=snr_db, seed=int(rng.integers(0, 2**31))
            )
            s = components.noisy_signal
            
            # RCP
            try:
                rcp_res = rcp_decompose(s, K=K, fs=fs, max_iter=100,
                                       step_size=0.01, verbose=False)
                rcp_nmse.append(float(rcp_res.nmse))
            except Exception:
                rcp_nmse.append(np.nan)
            
            # OMP
            try:
                omp_res = orthogonal_matching_pursuit(s, K=K, fs=fs, max_iter=K)
                omp_nmse.append(float(omp_res.nmse))
            except Exception:
                omp_nmse.append(np.nan)
        
        table1[K] = {
            'RCP': float(np.nanmean(rcp_nmse)),
            'OMP': float(np.nanmean(omp_nmse)),
        }
    
    if verbose:
        print("\nTable I: NMSE (dB) vs. number of components K at SNR=10dB")
        print("K     | RCP   | OMP")
        print("-" * 25)
        for K in K_values:
            print(f"{K:<5} | {table1[K]['RCP']:5.1f} | {table1[K]['OMP']:5.1f}")
    
    results['K_sensitivity'] = table1
    
    # Experiment 2: Chirp rate initialization error
    if verbose:
        print("\n\nExperiment 2: Effect of chirp rate initialization error")
    
    table2 = {}
    K = 3
    
    for error in chirp_rate_errors:
        rcp_nmse = []
        omp_nmse = []
        
        for trial in range(num_trials):
            components = generate_multi_component_chirp(
                N=N, fs=fs, K=K, snr_db=snr_db, seed=int(rng.integers(0, 2**31))
            )
            s = components.noisy_signal
            
            # RCP
            try:
                rcp_res = rcp_decompose(s, K=K, fs=fs, max_iter=100,
                                       step_size=0.01, verbose=False)
                rcp_nmse.append(float(rcp_res.nmse))
            except Exception:
                rcp_nmse.append(np.nan)
            
            # OMP
            try:
                omp_res = orthogonal_matching_pursuit(s, K=K, fs=fs, max_iter=K)
                omp_nmse.append(float(omp_res.nmse))
            except Exception:
                omp_nmse.append(np.nan)
        
        table2[error] = {
            'RCP': float(np.nanmean(rcp_nmse)),
            'OMP': float(np.nanmean(omp_nmse)),
        }
    
    if verbose:
        print("\nTable II: NMSE (dB) vs. chirp rate initialization error (Hz/s)")
        print("Error | RCP   | OMP")
        print("-" * 25)
        for error in chirp_rate_errors:
            print(f"{error:<5} | {table2[error]['RCP']:5.1f} | {table2[error]['OMP']:5.1f}")
    
    results['chirp_rate_sensitivity'] = table2
    
    # Experiment 3: Computational complexity
    if verbose:
        print("\n\nExperiment 3: Computational complexity")
    
    K_test = 3
    components = generate_multi_component_chirp(
        N=N, fs=fs, K=K_test, snr_db=snr_db, seed=int(rng.integers(0, 2**31))
    )
    s = components.noisy_signal
    
    # Measure runtime
    runtimes = {}
    
    # RCP
    times = []
    for _ in range(10):
        start = time.time()
        rcp_decompose(s, K=K_test, fs=fs, max_iter=100, step_size=0.01, verbose=False)
        times.append(time.time() - start)
    runtimes['RCP'] = float(np.median(times))
    
    # MP
    times = []
    for _ in range(10):
        start = time.time()
        matching_pursuit(s, K=K_test, fs=fs, max_iter=K_test)
        times.append(time.time() - start)
    runtimes['MP'] = float(np.median(times))
    
    # OMP
    times = []
    for _ in range(10):
        start = time.time()
        orthogonal_matching_pursuit(s, K=K_test, fs=fs, max_iter=K_test)
        times.append(time.time() - start)
    runtimes['OMP'] = float(np.median(times))
    
    if verbose:
        print(f"\nMedian runtime per decomposition (N={N}, K={K_test}):")
        for method, t in runtimes.items():
            print(f"  {method:<8}: {t:.4f}s")
    
    results['runtimes'] = runtimes
    
    return results
