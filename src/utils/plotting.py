"""
Publication-Quality Plotting Utilities.

This module provides functions for generating publication-quality figures
matching the style used in the paper. All figures use:
    - IEEE single-column width (3.5 inches)
    - Vector output (PDF/SVG)
    - Professional color palette
    - Consistent font sizes and styles
"""

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, List, Tuple, Dict
import os

# Set publication style
plt.rcParams.update({
    'figure.figsize': (3.5, 2.5),
    'figure.dpi': 300,
    'savefig.dpi': 600,
    'font.size': 8,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'legend.fontsize': 7,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'lines.linewidth': 1.2,
    'lines.markersize': 4,
    'axes.linewidth': 0.8,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.5,
})

# Professional color palette
COLORS = {
    'rcp': '#E74C3C',
    'omp': '#3498DB',
    'mp': '#2ECC71',
    'bp': '#F39C12',
    'ct': '#9B59B6',
    'vmd': '#1ABC9C',
    'stft': '#95A5A6',
}

MARKERS = {
    'rcp': 'o',
    'omp': 's',
    'mp': '^',
    'bp': 'D',
    'ct': 'v',
    'vmd': 'p',
}


def create_figure_paper_style(figsize: Optional[Tuple[float, float]] = None):
    """Create a figure with paper publication style.
    
    Args:
        figsize: Custom figure size. If None, uses IEEE single column.
        
    Returns:
        (fig, ax) tuple.
    """
    if figsize is None:
        figsize = (3.5, 2.5)
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    return fig, ax


def plot_convergence_comparison(
    histories: Dict[str, np.ndarray],
    methods: Optional[List[str]] = None,
    figsize: Optional[Tuple[float, float]] = None,
    ylabel: str = "Objective value $f(U_t)$",
    xlabel: str = "Iteration",
    title: Optional[str] = None,
    log_scale: bool = True,
    save_path: Optional[str] = None,
    max_iter: Optional[int] = None,
) -> plt.Figure:
    """Plot convergence comparison across methods (Figure 1 style).
    
    Args:
        histories: Dict mapping method_name -> objective_history array.
        methods: List of methods to plot (None = all).
        figsize: Figure size.
        ylabel: Y-axis label.
        xlabel: X-axis label.
        title: Plot title.
        log_scale: Use log scale for y-axis.
        save_path: Path to save figure.
        max_iter: Maximum iterations to display.
        
    Returns:
        Matplotlib figure.
    """
    fig, ax = create_figure_paper_style(figsize)
    
    if methods is None:
        methods = list(histories.keys())
    
    for method in methods:
        if method not in histories:
            continue
        hist = np.array(histories[method])
        if len(hist) == 0:
            continue
        
        iterations = np.arange(len(hist))
        if max_iter is not None:
            iterations = iterations[:max_iter]
            hist = hist[:max_iter]
        
        color = COLORS.get(method.lower(), '#333333')
        marker = MARKERS.get(method.lower(), '')
        label = method.upper() if len(method) <= 3 else method.title()
        
        # Plot every few points for clarity
        step = max(1, len(iterations) // 100)
        ax.plot(iterations[::step], hist[::step], 
                color=color, marker=marker, markevery=max(1, len(iterations)//10),
                label=label, linewidth=1.5, markersize=5)
    
    if log_scale:
        ax.set_yscale('log')
    
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    
    ax.legend(loc='upper right', framealpha=0.9, edgecolor='gray')
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches='tight', format='pdf')
        fig.savefig(save_path.replace('.pdf', '.png'), bbox_inches='tight', dpi=300)
    
    return fig


def plot_tf_representation(
    signal: np.ndarray,
    fs: float = 512.0,
    method: str = "stft",
    nperseg: int = 64,
    noverlap: int = 48,
    chirp_rate: Optional[float] = None,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot time-frequency representation (Figure 2 style).
    
    Args:
        signal: Input signal (N,).
        fs: Sampling rate.
        method: "stft", "rcp", or "ct".
        nperseg: STFT window length.
        noverlap: STFT overlap.
        chirp_rate: Chirp rate for CT (Hz/s).
        figsize: Figure size.
        title: Plot title.
        save_path: Path to save.
        
    Returns:
        Matplotlib figure.
    """
    from scipy.signal import stft as scipy_stft
    
    if figsize is None:
        figsize = (3.5, 2.0)
    
    fig, ax = create_figure_paper_style(figsize)
    fig.set_size_inches(figsize)
    
    s_np = np.array(signal)
    if np.iscomplexobj(signal):
        s_np = np.real(s_np)
    
    if method == "stft":
        f, t, Zxx = scipy_stft(s_np, fs=fs, nperseg=nperseg, noverlap=noverlap,
                               window='hann', boundary='zeros')
        tf_rep = np.abs(Zxx)
        extent = [t[0], t[-1], f[0], f[-1]]
        
    elif method == "ct":
        if chirp_rate is None:
            chirp_rate = 0.0
        
        N = len(s_np)
        dt = 1.0 / fs
        t_axis = np.arange(N) * dt
        
        demod = np.exp(-1j * np.pi * chirp_rate * t_axis**2)
        demod_signal = s_np * demod
        
        f, t, Zxx = scipy_stft(demod_signal, fs=fs, nperseg=nperseg, 
                                noverlap=noverlap, window='hann')
        tf_rep = np.abs(Zxx)
        extent = [t[0], t[-1], f[0], f[-1]]
        
    elif method == "rcp":
        nperseg_rcp = 128
        noverlap_rcp = 120
        f, t, Zxx = scipy_stft(s_np, fs=fs, nperseg=nperseg_rcp, 
                                noverlap=noverlap_rcp, window='gaussian',
                                boundary='zeros')
        tf_rep = np.abs(Zxx)
        extent = [t[0], t[-1], f[0], f[-1]]
    
    else:
        raise ValueError(f"Unknown TF method: {method}")
    
    im = ax.imshow(tf_rep, aspect='auto', origin='lower', extent=extent,
                   cmap='hot', interpolation='bilinear')
    
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    if title:
        ax.set_title(title)
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Magnitude")
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches='tight', format='pdf')
        fig.savefig(save_path.replace('.pdf', '.png'), bbox_inches='tight', dpi=300)
    
    return fig


def plot_nmse_vs_snr(
    results: Dict[str, Dict[float, List[float]]],
    methods: Optional[List[str]] = None,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot NMSE vs SNR for multiple methods (Figure 3 style).
    
    Args:
        results: Dict mapping method_name -> {snr_level: [nmse_values]}.
        methods: Methods to plot.
        figsize: Figure size.
        title: Plot title.
        save_path: Path to save.
        
    Returns:
        Matplotlib figure.
    """
    fig, ax = create_figure_paper_style(figsize)
    
    if methods is None:
        methods = list(results.keys())
    
    for method in methods:
        if method not in results:
            continue
        
        snr_levels = sorted(results[method].keys())
        mean_nmse = []
        std_nmse = []
        
        for snr in snr_levels:
            nmse_vals = results[method][snr]
            mean_nmse.append(np.mean(nmse_vals))
            std_nmse.append(np.std(nmse_vals, ddof=1))
        
        color = COLORS.get(method.lower(), '#333333')
        marker = MARKERS.get(method.lower(), 'o')
        label = method.upper() if len(method) <= 3 else method.title()
        
        ax.errorbar(snr_levels, mean_nmse, yerr=std_nmse,
                   color=color, marker=marker, markersize=6,
                   capsize=3, capthick=1, elinewidth=1,
                   label=label, linewidth=1.5)
    
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("NMSE (dB)")
    if title:
        ax.set_title(title)
    
    ax.legend(loc='lower right', framealpha=0.9, edgecolor='gray')
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches='tight', format='pdf')
        fig.savefig(save_path.replace('.pdf', '.png'), bbox_inches='tight', dpi=300)
    
    return fig


def plot_signal_reconstruction(
    s_true: np.ndarray,
    s_recon: np.ndarray,
    s_noisy: Optional[np.ndarray] = None,
    fs: float = 512.0,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot original, reconstructed, and residual signals.
    
    Args:
        s_true: Ground truth signal.
        s_recon: Reconstructed signal.
        s_noisy: Noisy input signal (optional).
        fs: Sampling rate.
        figsize: Figure size.
        title: Plot title.
        save_path: Path to save.
        
    Returns:
        Matplotlib figure.
    """
    if figsize is None:
        figsize = (3.5, 3.0)
    
    n_plots = 3 if s_noisy is not None else 2
    fig, axes = plt.subplots(n_plots, 1, figsize=figsize, sharex=True)
    if n_plots == 2:
        axes = [axes[0], axes[1]]
    
    N = len(s_true)
    t = np.arange(N) / fs
    
    s_true_np = np.real(np.array(s_true))
    s_recon_np = np.real(np.array(s_recon))
    residual = s_true_np - s_recon_np
    
    row = 0
    if s_noisy is not None:
        axes[0].plot(t, np.real(np.array(s_noisy)), 'gray', alpha=0.7, 
                    label='Noisy', linewidth=0.8)
        axes[0].plot(t, s_true_np, 'k', label='Clean', linewidth=1.0)
        axes[0].set_ylabel("Noisy Input")
        axes[0].legend(loc='upper right')
        row += 1
    
    axes[row].plot(t, s_true_np, 'k', label='Original', linewidth=1.0)
    axes[row].plot(t, s_recon_np, '--', color=COLORS['rcp'], 
                  label='Reconstructed', linewidth=1.2)
    axes[row].set_ylabel("Signal")
    axes[row].legend(loc='upper right')
    row += 1
    
    axes[row].plot(t, residual, 'r', alpha=0.7, linewidth=0.8)
    axes[row].set_ylabel("Residual")
    axes[row].set_xlabel("Time (s)")
    
    if title:
        fig.suptitle(title, fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches='tight', format='pdf')
        fig.savefig(save_path.replace('.pdf', '.png'), bbox_inches='tight', dpi=300)
    
    return fig


def create_results_table(
    results: Dict[str, Dict[str, float]],
    metrics: List[str] = ["nmse_mean", "nmse_std", "runtime_mean"],
    save_path: Optional[str] = None,
) -> str:
    """Create a formatted results table (Table I style).
    
    Args:
        results: Dict mapping method_name -> {metric: value}.
        metrics: List of metrics to include.
        save_path: Path to save LaTeX table.
        
    Returns:
        Formatted table string.
    """
    header = "| Method | " + " | ".join(metrics) + " |"
    separator = "|" + "|".join([" --- " for _ in range(len(metrics) + 1)]) + "|"
    
    rows = [header, separator]
    
    for method, values in results.items():
        row = f"| {method.upper()} | "
        row += " | ".join([f"{values.get(m, 'N/A'):.2f}" 
                           if isinstance(values.get(m), (int, float)) 
                           else str(values.get(m, 'N/A')) 
                           for m in metrics])
        row += " |"
        rows.append(row)
    
    table_str = "\n".join(rows)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            f.write("# Results Table\n\n")
            f.write(table_str)
            f.write("\n")
    
    return table_str
