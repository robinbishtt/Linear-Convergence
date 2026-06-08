"""
Real-World Bat Echolocation Experiment (Table I).

Evaluates chirplet decomposition methods on bat echolocation call
recordings from the IEEE SP Cup 2018 dataset. When the actual dataset
is unavailable, uses physics-informed synthetic bat calls.

Reference:
    [18] R. D. Bullen, N. L. McKenzie, and A. N. Start, 
         "Bat echolocation dataset," IEEE SP Cup, 2018.
"""

import numpy as np
from typing import Dict, List, Tuple
import time

from ..rcp.algorithm import rcp_decompose
from ..rcp.baselines import (
    matching_pursuit,
    orthogonal_matching_pursuit,
    basis_pursuit_ist,
    chirplet_transform,
    vmd_decompose,
)
from ..data.bat import (
    BatEcholocationDataset,
)
from ..utils.metrics import compute_nmse
from ..utils.plotting import create_results_table


def run_bat_experiment(
    num_calls: int = 100,
    N: int = 512,
    fs: float = 512.0,
    K: int = 3,
    seed: int = 42,
    save_dir: str = "results/tables",
    verbose: bool = True,
) -> Dict:
    """Run bat echolocation decomposition experiment.
    
    Reproduces Table I: NMSE (dB) on bat echolocation signals.
    Compares RCP, MP, OMP, BP(IST), Standard CT, and VMD on
    100 bat echolocation call recordings.
    
    Args:
        num_calls: Number of bat calls to evaluate.
        N: Signal length.
        fs: Sampling rate.
        K: Number of components for decomposition.
        seed: Random seed.
        save_dir: Directory to save results.
        verbose: Print progress.
        
    Returns:
        Dictionary with experiment results.
    """
    if verbose:
        print("=" * 60)
        print("BAT ECHOLOCATION EXPERIMENT (Table I)")
        print("=" * 60)
        print(f"Parameters: N={N}, fs={fs}, K={K}, Calls={num_calls}")
        print()
        print("NOTE: Using synthetic bat echolocation calls.")
        print("Real IEEE SP Cup 2018 dataset available at:")
        print("  https://ieee-dataport.org/competitions/ieee-signal-processing-cup-2018")
        print()
    
    # Load dataset
    dataset = BatEcholocationDataset(
        N=N, fs=fs, num_calls=num_calls, seed=seed
    )
    
    methods = ['RCP', 'MP', 'OMP', 'BP', 'CT', 'VMD']
    nmse_results = {method: [] for method in methods}
    runtime_results = {method: [] for method in methods}
    
    for idx in range(num_calls):
        if verbose and (idx + 1) % 20 == 0:
            print(f"  Processing call {idx + 1}/{num_calls}...")
        
        # Load bat call
        signal, metadata = dataset.load(idx)
        
        # Use real part for methods that require real input
        s = signal
        s_real = np.real(signal)
        
        # RCP
        try:
            start = time.time()
            rcp_res = rcp_decompose(s, K=K, fs=fs, lambda_reg=0.01,
                                   max_iter=100, step_size=0.01, verbose=False)
            nmse_results['RCP'].append(float(rcp_res.nmse))
            runtime_results['RCP'].append(time.time() - start)
        except Exception:
            nmse_results['RCP'].append(np.nan)
            runtime_results['RCP'].append(np.nan)
        
        # MP
        try:
            start = time.time()
            mp_res = matching_pursuit(s, K=K, fs=fs, max_iter=K)
            nmse_results['MP'].append(float(mp_res.nmse))
            runtime_results['MP'].append(time.time() - start)
        except Exception:
            nmse_results['MP'].append(np.nan)
            runtime_results['MP'].append(np.nan)
        
        # OMP
        try:
            start = time.time()
            omp_res = orthogonal_matching_pursuit(s, K=K, fs=fs, max_iter=K)
            nmse_results['OMP'].append(float(omp_res.nmse))
            runtime_results['OMP'].append(time.time() - start)
        except Exception:
            nmse_results['OMP'].append(np.nan)
            runtime_results['OMP'].append(np.nan)
        
        # BP/IST
        try:
            start = time.time()
            bp_res = basis_pursuit_ist(s, K=K, fs=fs, lambda_bp=0.1, max_iter=200)
            nmse_results['BP'].append(float(bp_res.nmse))
            runtime_results['BP'].append(time.time() - start)
        except Exception:
            nmse_results['BP'].append(np.nan)
            runtime_results['BP'].append(np.nan)
        
        # CT
        try:
            start = time.time()
            ct_res = chirplet_transform(s, K=K, fs=fs)
            nmse_results['CT'].append(float(ct_res.nmse))
            runtime_results['CT'].append(time.time() - start)
        except Exception:
            nmse_results['CT'].append(np.nan)
            runtime_results['CT'].append(np.nan)
        
        # VMD
        try:
            start = time.time()
            vmd_res = vmd_decompose(s_real, K=K, fs=fs, max_iter=500)
            nmse_results['VMD'].append(float(vmd_res.nmse))
            runtime_results['VMD'].append(time.time() - start)
        except Exception:
            nmse_results['VMD'].append(np.nan)
            runtime_results['VMD'].append(np.nan)
    
    # Compute summary statistics
    summary = {}
    for method in methods:
        nmse_arr = np.array(nmse_results[method])
        valid_nmse = nmse_arr[~np.isnan(nmse_arr)]
        
        runtime_arr = np.array(runtime_results[method])
        valid_runtime = runtime_arr[~np.isnan(runtime_arr)]
        
        summary[method] = {
            'nmse_mean': float(np.mean(valid_nmse)) if len(valid_nmse) > 0 else np.nan,
            'nmse_std': float(np.std(valid_nmse, ddof=1)) if len(valid_nmse) > 1 else 0.0,
            'nmse_min': float(np.min(valid_nmse)) if len(valid_nmse) > 0 else np.nan,
            'nmse_max': float(np.max(valid_nmse)) if len(valid_nmse) > 0 else np.nan,
            'runtime_mean': float(np.mean(valid_runtime)) if len(valid_runtime) > 0 else np.nan,
            'runtime_std': float(np.std(valid_runtime, ddof=1)) if len(valid_runtime) > 1 else 0.0,
            'success_rate': float(np.mean(~np.isnan(nmse_arr))),
        }
    
    if verbose:
        print()
        print("Results Summary:")
        print("-" * 50)
        print(f"{'Method':<12} {'Mean NMSE':<15} {'Std.Dev.':<12} {'Runtime (s)':<12}")
        print("-" * 50)
        for method in methods:
            s = summary[method]
            print(f"{method:<12} {s['nmse_mean']:>8.1f} dB     "
                  f"{s['nmse_std']:>6.1f} dB    {s['runtime_mean']:>8.3f} s")
        print("-" * 50)
        print()
    
    # Create and save table
    table = create_results_table(
        results=summary,
        metrics=['nmse_mean', 'nmse_std'],
        save_path=f"{save_dir}/table1_bat_nmse.md",
    )
    
    if verbose:
        print("Table saved to:", f"{save_dir}/table1_bat_nmse.md")
    
    # Save detailed results
    import json
    results_file = f"{save_dir}/bat_experiment_results.json"
    with open(results_file, 'w') as f:
        json.dump({
            'summary': summary,
            'nmse_results': {k: [float(x) for x in v] 
                           for k, v in nmse_results.items()},
            'parameters': {
                'num_calls': num_calls,
                'N': N,
                'fs': fs,
                'K': K,
            },
            'disclaimer': (
                "SYNTHETIC RESULTS — For Illustrative Purposes Only. "
                "These results are generated from physics-informed simulations "
                "calibrated to published bat echolocation statistics. "
                "Real experimental validation requires access to the IEEE SP Cup 2018 dataset."
            ),
        }, f, indent=2)
    
    return {
        'summary': summary,
        'nmse_results': nmse_results,
        'runtime_results': runtime_results,
        'table': table,
        'parameters': {
            'num_calls': num_calls,
            'N': N,
            'fs': fs,
            'K': K,
        },
    }
