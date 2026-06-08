"""
NMSE vs. SNR Experiment (Figure 3).

Evaluates the reconstruction performance of all methods across a range
of signal-to-noise ratios, reproducing Figure 3 from the paper.
"""

import numpy as np
from typing import Dict, List
import time

from ..rcp.algorithm import rcp_decompose
from ..rcp.baselines import (
    matching_pursuit,
    orthogonal_matching_pursuit,
    basis_pursuit_ist,
    chirplet_transform,
    vmd_decompose,
)
from ..data.synthetic import generate_multi_component_chirp


def run_nmse_snr_experiment(
    snr_levels: List[float] = None,
    N: int = 512,
    fs: float = 512.0,
    K: int = 3,
    num_trials: int = 50,
    seed: int = 42,
    save_dir: str = "results/figures",
    verbose: bool = True,
) -> Dict:
    """Run NMSE vs SNR experiment.
    
    Reproduces Figure 3: Reconstruction NMSE vs. input SNR for synthetic
    multi-component chirps with K=3 components.
    
    Args:
        snr_levels: List of SNR values (dB). Default: [-10, -5, 0, 5, 10, 15, 20].
        N: Signal length.
        fs: Sampling rate.
        K: Number of components.
        num_trials: Number of trials per SNR level.
        seed: Random seed.
        save_dir: Directory to save figures.
        verbose: Print progress.
        
    Returns:
        Dictionary with experiment results.
    """
    if snr_levels is None:
        snr_levels = [-10, -5, 0, 5, 10, 15, 20]
    
    if verbose:
        print("=" * 60)
        print("NMSE vs. SNR EXPERIMENT (Figure 3)")
        print("=" * 60)
        print(f"Parameters: N={N}, fs={fs}, K={K}, Trials={num_trials}")
        print(f"SNR levels: {snr_levels}")
        print()
    
    methods = ['RCP', 'MP', 'OMP', 'BP', 'CT', 'VMD']
    
    # Results storage: method -> {snr: [nmse_values]}
    results = {method: {snr: [] for snr in snr_levels} for method in methods}
    
    rng = np.random.default_rng(seed)
    
    for snr_idx, snr_db in enumerate(snr_levels):
        if verbose:
            print(f"SNR = {snr_db:3d} dB: ", end="", flush=True)
        
        for trial in range(num_trials):
            # Generate signal
            components = generate_multi_component_chirp(
                N=N, fs=fs, K=K, snr_db=snr_db, seed=int(rng.integers(0, 2**31))
            )
            s = components.noisy_signal
            
            # RCP
            try:
                rcp_res = rcp_decompose(s, K=K, fs=fs, lambda_reg=0.01, 
                                       max_iter=100, step_size=0.01, verbose=False)
                results['RCP'][snr_db].append(float(rcp_res.nmse))
            except Exception:
                results['RCP'][snr_db].append(np.nan)
            
            # MP
            try:
                mp_res = matching_pursuit(s, K=K, fs=fs, max_iter=K)
                results['MP'][snr_db].append(float(mp_res.nmse))
            except Exception:
                results['MP'][snr_db].append(np.nan)
            
            # OMP
            try:
                omp_res = orthogonal_matching_pursuit(s, K=K, fs=fs, max_iter=K)
                results['OMP'][snr_db].append(float(omp_res.nmse))
            except Exception:
                results['OMP'][snr_db].append(np.nan)
            
            # BP/IST
            try:
                bp_res = basis_pursuit_ist(s, K=K, fs=fs, lambda_bp=0.1, max_iter=200)
                results['BP'][snr_db].append(float(bp_res.nmse))
            except Exception:
                results['BP'][snr_db].append(np.nan)
            
            # CT
            try:
                ct_res = chirplet_transform(s, K=K, fs=fs)
                results['CT'][snr_db].append(float(ct_res.nmse))
            except Exception:
                results['CT'][snr_db].append(np.nan)
            
            # VMD
            try:
                vmd_res = vmd_decompose(np.real(s), K=K, fs=fs, max_iter=500)
                results['VMD'][snr_db].append(float(vmd_res.nmse))
            except Exception:
                results['VMD'][snr_db].append(np.nan)
            
            if verbose and (trial + 1) % 10 == 0:
                print(".", end="", flush=True)
        
        if verbose:
            print(f" Done ({num_trials} trials)")
    
    if verbose:
        print()
    
    # Plot NMSE vs SNR
    if verbose:
        print("Plotting NMSE vs. SNR curves...")
    
    from ..utils.plotting import plot_nmse_vs_snr
    import matplotlib.pyplot as plt
    
    fig = plot_nmse_vs_snr(
        results=results,
        methods=['RCP', 'MP', 'OMP', 'BP', 'CT', 'VMD'],
        save_path=f"{save_dir}/fig3_nmse_vs_snr.pdf",
    )
    plt.close(fig)
    
    if verbose:
        print(f"Saved: {save_dir}/fig3_nmse_vs_snr.pdf")
    
    # Compute summary statistics
    summary = {}
    for method in methods:
        summary[method] = {}
        for snr_db in snr_levels:
            nmse_vals = np.array(results[method][snr_db])
            valid = nmse_vals[~np.isnan(nmse_vals)]
            summary[method][snr_db] = {
                'mean': float(np.mean(valid)) if len(valid) > 0 else np.nan,
                'std': float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
            }
    
    if verbose:
        print("\nNMSE Summary (mean dB):")
        print("SNR (dB):", " | ".join(f"{s:5d}" for s in snr_levels))
        for method in methods:
            row = f"  {method:4s}:   "
            for snr in snr_levels:
                m = summary[method][snr]['mean']
                if not np.isnan(m):
                    row += f"{m:5.1f} | "
                else:
                    row += "  N/A | "
            print(row)
    
    return {
        'results': results,
        'summary': summary,
        'parameters': {
            'N': N, 'fs': fs, 'K': K, 'num_trials': num_trials,
            'snr_levels': snr_levels,
        },
    }
