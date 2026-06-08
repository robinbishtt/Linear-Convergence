"""
Evaluation Metrics for Chirplet Decomposition.

This module implements various metrics used to evaluate the quality
of chirplet decompositions.
"""

import numpy as np
from typing import Optional, Dict, List


def compute_nmse(s_true: np.ndarray, s_recon: np.ndarray) -> float:
    """Compute Normalized Mean-Square Error in dB.
    
    NMSE(dB) = 10 * log10( ||s_true - s_recon||^2 / ||s_true||^2 )
    
    Args:
        s_true: Original (ground truth) signal.
        s_recon: Reconstructed signal.
        
    Returns:
        NMSE in decibels.
    """
    signal_power = np.sum(np.abs(s_true)**2)
    error_power = np.sum(np.abs(s_true - s_recon)**2)
    nmse_linear = error_power / (signal_power + 1e-12)
    return float(10.0 * np.log10(nmse_linear + 1e-12))


def compute_snr(signal: np.ndarray, noise: np.ndarray) -> float:
    """Compute Signal-to-Noise Ratio in dB.
    
    SNR(dB) = 10 * log10( ||signal||^2 / ||noise||^2 )
    
    Args:
        signal: Clean signal.
        noise: Noise realization.
        
    Returns:
        SNR in decibels.
    """
    signal_power = np.sum(np.abs(signal)**2)
    noise_power = np.sum(np.abs(noise)**2)
    snr_db = 10.0 * np.log10(signal_power / (noise_power + 1e-12))
    return float(snr_db)


def compute_correlation(s_true: np.ndarray, s_recon: np.ndarray) -> float:
    """Compute correlation coefficient between signals.
    
    rho = |<s_true, s_recon>| / (||s_true|| * ||s_recon||)
    
    Args:
        s_true: Original signal.
        s_recon: Reconstructed signal.
        
    Returns:
        Correlation coefficient in [0, 1].
    """
    inner = np.abs(np.sum(np.conj(s_true) * s_recon))
    norm_true = np.sqrt(np.sum(np.abs(s_true)**2))
    norm_recon = np.sqrt(np.sum(np.abs(s_recon)**2))
    correlation = inner / (norm_true * norm_recon + 1e-12)
    return float(np.clip(correlation, 0.0, 1.0))


def compute_convergence_rate(objective_history: np.ndarray) -> dict:
    """Analyze the convergence rate from objective history.
    
    Fits the model: log(obj_t - obj*) = -rate * t + const
    to estimate the linear convergence rate.
    
    Args:
        objective_history: Array of objective values over iterations.
        
    Returns:
        Dictionary with convergence analysis.
    """
    obj = np.array(objective_history)
    T = len(obj)
    
    if T < 10:
        return {"rate": 0.0, "half_life": float('inf'), "R_squared": 0.0}
    
    obj_star = obj[-1]
    gap = obj - obj_star
    valid_idx = gap > 1e-12
    
    if np.sum(valid_idx) < 10:
        return {"rate": 0.0, "half_life": float('inf'), "R_squared": 0.0}
    
    t_vals = np.arange(T)[valid_idx]
    log_gap = np.log(gap[valid_idx])
    
    A = np.vstack([t_vals, np.ones(len(t_vals))]).T
    rate, intercept = np.linalg.lstsq(A, log_gap, rcond=None)[0]
    
    predicted = rate * t_vals + intercept
    ss_res = np.sum((log_gap - predicted)**2)
    ss_tot = np.sum((log_gap - np.mean(log_gap))**2)
    r_squared = 1 - ss_res / (ss_tot + 1e-12)
    
    half_life = -np.log(2) / rate if rate < 0 else float('inf')
    
    return {
        "rate": float(-rate),
        "half_life": float(half_life),
        "R_squared": float(r_squared),
        "intercept": float(intercept),
    }


def compute_reconstruction_quality(s_true: np.ndarray, 
                                    s_recon: np.ndarray) -> dict:
    """Compute comprehensive reconstruction quality metrics.
    
    Args:
        s_true: Ground truth signal.
        s_recon: Reconstructed signal.
        
    Returns:
        Dictionary with all quality metrics.
    """
    return {
        "nmse_db": compute_nmse(s_true, s_recon),
        "correlation": compute_correlation(s_true, s_recon),
        "relative_error": float(np.sqrt(np.sum(np.abs(s_true - s_recon)**2)) / 
                               np.sqrt(np.sum(np.abs(s_true)**2))),
    }


def statistical_test(results_dict: dict, method1: str, method2: str) -> dict:
    """Perform paired t-test between two methods.
    
    Args:
        results_dict: Dictionary mapping method_name -> list of NMSE values.
        method1: First method name.
        method2: Second method name.
        
    Returns:
        Dictionary with test statistics.
    """
    from scipy import stats
    
    vals1 = np.array(results_dict[method1])
    vals2 = np.array(results_dict[method2])
    
    t_stat, p_value = stats.ttest_rel(vals1, vals2)
    
    diff = vals1 - vals2
    cohens_d = np.mean(diff) / (np.std(diff, ddof=1) + 1e-12)
    
    return {
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "cohens_d": float(cohens_d),
        "mean_diff": float(np.mean(diff)),
        "significant": bool(p_value < 0.05),
    }


def compute_summary_statistics(values: list) -> dict:
    """Compute summary statistics for a list of metric values.
    
    Args:
        values: List of float values.
        
    Returns:
        Dictionary with mean, std, min, max, median.
    """
    arr = np.array(values)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "count": len(values),
    }
