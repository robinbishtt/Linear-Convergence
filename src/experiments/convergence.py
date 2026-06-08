"""
Convergence Comparison Experiment (Figure 1).

This module implements the convergence comparison experiment that
reproduces Figure 1 from the paper. It compares:
    - RCP (proposed)
    - Matching Pursuit (MP)
    - Orthogonal Matching Pursuit (OMP)
    - Basis Pursuit / Iterative Soft Thresholding (BP/IST)
"""

import numpy as np
from typing import Dict, List, Optional
import time

from ..rcp.algorithm import rcp_decompose
from ..rcp.baselines import (
    matching_pursuit,
    orthogonal_matching_pursuit,
    basis_pursuit_ist,
)
from ..data.synthetic import generate_multi_component_chirp


def run_convergence_experiment(
    N: int = 512,
    fs: float = 512.0,
    K: int = 3,
    snr_db: float = 10.0,
    seed: int = 42,
    save_dir: str = "results/figures",
    verbose: bool = True,
) -> Dict:
    """Run convergence comparison experiment.
    
    Reproduces Figure 1: Convergence comparison of RCP vs. MP, OMP, BP(IST)
    on synthetic multi-component chirps with K=3 at SNR=10dB.
    
    Args:
        N: Signal length.
        fs: Sampling rate.
        K: Number of components.
        snr_db: Signal-to-noise ratio.
        seed: Random seed.
        save_dir: Directory to save figures.
        verbose: Print progress.
        
    Returns:
        Dictionary with experiment results.
    """
    if verbose:
        print("=" * 60)
        print("CONVERGENCE COMPARISON EXPERIMENT (Figure 1)")
        print("=" * 60)
        print(f"Parameters: N={N}, fs={fs}, K={K}, SNR={snr_db}dB")
        print()
    
    # Generate synthetic signal
    components = generate_multi_component_chirp(
        N=N, fs=fs, K=K, snr_db=snr_db, seed=seed
    )
    s = components.noisy_signal
    
    if verbose:
        print(f"Generated synthetic signal with {K} components")
        print(f"Actual SNR: {components.snr_db:.1f} dB")
        print()
    
    # Run all methods
    results = {}
    histories = {}
    
    # RCP (proposed)
    if verbose:
        print("Running RCP (proposed)...")
    start = time.time()
    rcp_result = rcp_decompose(
        s, K=K, fs=fs, lambda_reg=0.01, max_iter=100,
        step_size=0.01, verbose=False
    )
    rcp_time = time.time() - start
    results['RCP'] = {
        'nmse': rcp_result.nmse,
        'runtime': rcp_time,
        'iterations': rcp_result.iterations,
        'converged': rcp_result.converged,
    }
    histories['RCP'] = np.array(rcp_result.objective_history)
    if verbose:
        print(f"  NMSE: {rcp_result.nmse:.2f} dB, "
              f"Time: {rcp_time:.3f}s, "
              f"Iterations: {rcp_result.iterations}")
    
    # Matching Pursuit
    if verbose:
        print("Running MP...")
    start = time.time()
    mp_result = matching_pursuit(s, K=K, fs=fs, max_iter=K)
    mp_time = time.time() - start
    results['MP'] = {
        'nmse': mp_result.nmse,
        'runtime': mp_time,
        'dictionary_size': mp_result.params.get('dictionary_size', 0),
    }
    histories['MP'] = np.array(mp_result.objective_history)
    if verbose:
        print(f"  NMSE: {mp_result.nmse:.2f} dB, "
              f"Time: {mp_time:.3f}s")
    
    # Orthogonal Matching Pursuit
    if verbose:
        print("Running OMP...")
    start = time.time()
    omp_result = orthogonal_matching_pursuit(s, K=K, fs=fs, max_iter=K)
    omp_time = time.time() - start
    results['OMP'] = {
        'nmse': omp_result.nmse,
        'runtime': omp_time,
        'dictionary_size': omp_result.params.get('dictionary_size', 0),
    }
    histories['OMP'] = np.array(omp_result.objective_history)
    if verbose:
        print(f"  NMSE: {omp_result.nmse:.2f} dB, "
              f"Time: {omp_time:.3f}s")
    
    # Basis Pursuit / IST
    if verbose:
        print("Running BP (IST)...")
    start = time.time()
    bp_result = basis_pursuit_ist(s, K=K, fs=fs, lambda_bp=0.1, max_iter=200)
    bp_time = time.time() - start
    results['BP'] = {
        'nmse': bp_result.nmse,
        'runtime': bp_time,
        'dictionary_size': bp_result.params.get('dictionary_size', 0),
    }
    histories['BP'] = np.array(bp_result.objective_history)
    if verbose:
        print(f"  NMSE: {bp_result.nmse:.2f} dB, "
              f"Time: {bp_time:.3f}s")
    
    # Plot convergence curves
    if verbose:
        print(f"\nPlotting convergence curves...")
    
    # Pad histories to same length for plotting
    max_len = max(len(h) for h in histories.values())
    for method in histories:
        if len(histories[method]) < max_len:
            last_val = histories[method][-1] if len(histories[method]) > 0 else 0
            histories[method] = np.pad(
                histories[method], 
                (0, max_len - len(histories[method])),
                mode='edge'
            )
    
    from ..utils.plotting import plot_convergence_comparison
    import matplotlib.pyplot as plt
    
    fig = plot_convergence_comparison(
        histories=histories,
        methods=['RCP', 'MP', 'OMP', 'BP'],
        ylabel="Objective value $f(U_t)$",
        xlabel="Iteration",
        log_scale=True,
        save_path=f"{save_dir}/fig1_convergence_comparison.pdf",
    )
    plt.close(fig)
    
    if verbose:
        print(f"Saved: {save_dir}/fig1_convergence_comparison.pdf")
        print()
        print("Results Summary:")
        for method, res in results.items():
            print(f"  {method:10s}: NMSE={res['nmse']:7.2f} dB, "
                  f"Time={res['runtime']:6.3f}s")
    
    return {
        'results': results,
        'histories': histories,
        'signal': s,
        'components': components,
    }
