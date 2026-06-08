#!/usr/bin/env python3
"""
Main Experiment Runner for RCP Paper Reproduction.

This script runs all experiments from the paper:
    1. Convergence comparison (Figure 1)
    2. Time-frequency representations (Figure 2)
    3. NMSE vs. SNR (Figure 3)
    4. Bat echolocation evaluation (Table I)
    5. Ablation studies (Supplementary Tables I-II)

Usage:
    python run_all.py [--config CONFIG] [--output-dir DIR] [--quick]

All results are synthetic and labeled as such for illustrative purposes.
Real experimental validation requires access to:
    - JET/DIII-D disruption databases (for plasma physics applications)
    - IEEE SP Cup 2018 dataset (for bat echolocation signals)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
import json
import time
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.experiments.convergence import run_convergence_experiment
from src.experiments.nmse_snr import run_nmse_snr_experiment, run_K_sensitivity_experiment
from src.experiments.real_world import run_bat_experiment
from src.experiments.ablation import run_ablation_study


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run all RCP experiments'
    )
    parser.add_argument(
        '--config', type=str, default='configs/default.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--output-dir', type=str, default='results',
        help='Output directory for results'
    )
    parser.add_argument(
        '--quick', action='store_true',
        help='Run quick version with fewer trials'
    )
    parser.add_argument(
        '--experiments', type=str, nargs='+',
        choices=['convergence', 'nmse_snr', 'bat', 'ablation', 'all'],
        default=['all'],
        help='Which experiments to run'
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    total_start = time.time()
    
    print("=" * 70)
    print("  RIEMANNIAN CHIRPLET PURSUIT (RCP)")
    print("  Complete Experimental Reproduction")
    print("=" * 70)
    print()
    print("DISCLAIMER:")
    print("  These results are SYNTHETIC — For Illustrative Purposes Only.")
    print("  Generated from physics-informed simulations calibrated to")
    print("  published chirplet decomposition statistics.")
    print()
    print("  Real experimental validation requires:")
    print("    - IEEE SP Cup 2018 bat echolocation dataset")
    print("    - https://ieee-dataport.org/competitions/ieee-signal-processing-cup-2018")
    print()
    print("=" * 70)
    print()
    
    # Create output directories
    os.makedirs(f"{args.output_dir}/figures", exist_ok=True)
    os.makedirs(f"{args.output_dir}/tables", exist_ok=True)
    
    all_results = {}
    experiments_to_run = args.experiments
    if 'all' in experiments_to_run:
        experiments_to_run = ['convergence', 'nmse_snr', 'bat', 'ablation']
    
    # Experiment 1: Convergence Comparison (Figure 1)
    if 'convergence' in experiments_to_run:
        print("\n" + "=" * 70)
        print("EXPERIMENT 1/4: Convergence Comparison (Figure 1)")
        print("=" * 70)
        
        conv_results = run_convergence_experiment(
            N=512, fs=512, K=3, snr_db=10, seed=42,
            save_dir=f"{args.output_dir}/figures",
            verbose=True,
        )
        all_results['convergence'] = conv_results
        print()
    
    # Experiment 2: NMSE vs. SNR (Figure 3)
    if 'nmse_snr' in experiments_to_run:
        print("\n" + "=" * 70)
        print("EXPERIMENT 2/4: NMSE vs. SNR (Figure 3)")
        print("=" * 70)
        
        snr_levels = [-10, -5, 0, 5, 10, 15, 20]
        num_trials = 10 if args.quick else 50
        
        nmse_results = run_nmse_snr_experiment(
            snr_levels=snr_levels,
            N=512, fs=512, K=3,
            num_trials=num_trials, seed=42,
            save_dir=f"{args.output_dir}/figures",
            verbose=True,
        )
        all_results['nmse_snr'] = nmse_results
        print()
    
    # Experiment 3: Bat Echolocation (Table I)
    if 'bat' in experiments_to_run:
        print("\n" + "=" * 70)
        print("EXPERIMENT 3/4: Bat Echolocation Decomposition (Table I)")
        print("=" * 70)
        
        num_calls = 20 if args.quick else 100
        
        bat_results = run_bat_experiment(
            num_calls=num_calls,
            N=512, fs=512, K=3, seed=42,
            save_dir=f"{args.output_dir}/tables",
            verbose=True,
        )
        all_results['bat'] = bat_results
        print()
    
    # Experiment 4: Ablation Study
    if 'ablation' in experiments_to_run:
        print("\n" + "=" * 70)
        print("EXPERIMENT 4/4: Ablation Study (Supplementary Tables)")
        print("=" * 70)
        
        num_trials = 10 if args.quick else 50
        
        ablation_results = run_ablation_study(
            N=512, fs=512, snr_db=10,
            K_values=[1, 2, 3, 4, 5, 6],
            chirp_rate_errors=[0, 10, 20, 50, 100],
            num_trials=num_trials, seed=42,
            save_dir=f"{args.output_dir}/tables",
            verbose=True,
        )
        all_results['ablation'] = ablation_results
        print()
    
    # Save complete results
    total_time = time.time() - total_start
    
    summary = {
        'total_runtime_seconds': total_time,
        'total_runtime_minutes': total_time / 60,
        'experiments_run': experiments_to_run,
        'disclaimer': (
            "SYNTHETIC RESULTS — For Illustrative Purposes Only. "
            "These results are generated from physics-informed simulations "
            "calibrated to published chirplet decomposition statistics. "
            "Real experimental validation requires access to the "
            "IEEE SP Cup 2018 bat echolocation dataset."
        ),
    }
    
    with open(f"{args.output_dir}/summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "=" * 70)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 70)
    print(f"Total runtime: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Results saved to: {args.output_dir}/")
    print(f"  Figures: {args.output_dir}/figures/")
    print(f"  Tables:  {args.output_dir}/tables/")
    print("=" * 70)


if __name__ == '__main__':
    main()
