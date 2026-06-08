"""
Baseline Methods for Chirplet Decomposition Comparison.

This module implements all baseline methods compared against RCP:
    1. Matching Pursuit (MP) - Mallat & Zhang, 1993
    2. Orthogonal Matching Pursuit (OMP) - Pati et al., 1993
    3. Basis Pursuit via Iterative Soft Thresholding (BP/IST)
    4. Standard Chirplet Transform (CT)
    5. Variational Mode Decomposition (VMD) - Dragomiretskiy & Zosso, 2014

All methods implemented in NumPy (the paper used MATLAB).

References:
    [5] Mallat & Zhang, IEEE Trans. Signal Process., 1993.
    [6] Pati et al., Asilomar, 1993.
    [8] Chen et al., SIAM Rev., 2001.
    [10] Mann & Haykin, Opt. Eng., 1995.
    [15] Dragomiretskiy & Zosso, IEEE Trans. Signal Process., 2014.
"""

import numpy as np
from typing import Tuple, Optional, NamedTuple
from scipy.signal import hilbert


class BaselineResult(NamedTuple):
    """Result structure for baseline decomposition methods."""
    reconstructed: np.ndarray
    residual: np.ndarray
    atoms: Optional[np.ndarray]
    amplitudes: Optional[np.ndarray]
    nmse: float
    runtime: float
    objective_history: np.ndarray
    params: dict


def build_chirplet_dictionary(N: int, fs: float, Gt: int = 50, 
                               Gf: int = 100, Gc: int = 20,
                               sigma: float = 0.02) -> Tuple[np.ndarray, np.ndarray]:
    """Build a chirplet dictionary via grid sampling.
    
    Creates a dictionary of chirplet atoms sampled on a grid of
    time-frequency-chirp rate parameters.
    
    Args:
        N: Signal length.
        fs: Sampling rate.
        Gt: Number of time grid points.
        Gf: Number of frequency grid points.
        Gc: Number of chirp rate grid points.
        sigma: Time duration parameter.
        
    Returns:
        (D, params) where D is (N, M) dictionary with M = Gt*Gf*Gc atoms,
        and params is (M, 4) array of [t, f, c, sigma] for each atom.
    """
    from .algorithm import chirplet_atom
    
    T = N / fs
    dt = 1.0 / fs
    
    # Grids
    t_grid = np.linspace(0.1 * T, 0.9 * T, Gt)
    f_grid = np.linspace(5.0, fs / 2 - 5.0, Gf)
    c_max = fs / T
    c_grid = np.linspace(-c_max, c_max, Gc)
    
    # Generate all atoms
    atoms_list = []
    params_list = []
    
    for t in t_grid:
        for f in f_grid:
            for c in c_grid:
                atom = chirplet_atom(float(t), float(f), float(c), sigma, N, fs)
                atoms_list.append(atom)
                params_list.append([float(t), float(f), float(c), sigma])
    
    D = np.stack(atoms_list, axis=1)  # (N, M)
    params = np.array(params_list)  # (M, 4)
    
    return D, params


def matching_pursuit(s: np.ndarray, K: int, fs: float = 512.0,
                     max_iter: Optional[int] = None,
                     Gt: int = 50, Gf: int = 100, Gc: int = 20,
                     sigma: float = 0.02, verbose: bool = False) -> BaselineResult:
    """Matching Pursuit (MP) for chirplet decomposition.
    
    Greedy algorithm that iteratively selects the atom most correlated
    with the residual and subtracts its contribution.
    
    Args:
        s: Input signal (N,).
        K: Number of components.
        fs: Sampling rate.
        max_iter: Maximum iterations (default: K).
        Gt, Gf, Gc: Grid sizes for dictionary.
        sigma: Time duration parameter.
        verbose: Print progress.
        
    Returns:
        BaselineResult with decomposition.
    """
    import time
    start = time.time()
    
    N = len(s)
    if max_iter is None:
        max_iter = K
    
    # Build dictionary
    D, params = build_chirplet_dictionary(N, fs, Gt, Gf, Gc, sigma)
    M = D.shape[1]
    
    # Normalize dictionary atoms
    norms = np.sqrt(np.sum(np.abs(D)**2, axis=0, keepdims=True))
    D_norm = D / np.maximum(norms, 1e-12)
    
    # MP iterations
    r = s.copy()
    selected_atoms = []
    selected_alphas = []
    obj_history = []
    
    for k in range(min(max_iter, K)):
        # Correlations with all atoms
        correlations = np.sum(np.conj(D_norm) * r[:, None], axis=0)
        abs_corr = np.abs(correlations)
        
        # Select best atom
        best_idx = int(np.argmax(abs_corr))
        best_atom = D_norm[:, best_idx]
        alpha = correlations[best_idx]
        
        # Update residual
        r = r - alpha * best_atom
        
        selected_atoms.append(best_atom)
        selected_alphas.append(alpha)
        
        # Objective (residual energy)
        obj_history.append(float(np.sum(np.abs(r)**2)))
    
    # Reconstruction
    if selected_atoms:
        atoms = np.stack(selected_atoms, axis=1)
        alphas = np.array(selected_alphas)
        s_recon = np.dot(atoms, alphas)
    else:
        atoms = None
        alphas = None
        s_recon = np.zeros_like(s)
    
    residual = s - s_recon
    nmse = compute_nmse(s, s_recon)
    runtime = time.time() - start
    
    return BaselineResult(
        reconstructed=s_recon,
        residual=residual,
        atoms=atoms,
        amplitudes=alphas,
        nmse=nmse,
        runtime=runtime,
        objective_history=np.array(obj_history),
        params={'K': K, 'dictionary_size': M}
    )


def orthogonal_matching_pursuit(s: np.ndarray, K: int, fs: float = 512.0,
                                max_iter: Optional[int] = None,
                                Gt: int = 50, Gf: int = 100, Gc: int = 20,
                                sigma: float = 0.02, 
                                verbose: bool = False) -> BaselineResult:
    """Orthogonal Matching Pursuit (OMP) for chirplet decomposition.
    
    Like MP but with orthogonalization at each step.
    
    Args:
        s: Input signal (N,).
        K: Number of components.
        fs: Sampling rate.
        max_iter: Maximum iterations.
        Gt, Gf, Gc: Grid sizes.
        sigma: Time duration parameter.
        verbose: Print progress.
        
    Returns:
        BaselineResult with decomposition.
    """
    import time
    start = time.time()
    
    N = len(s)
    if max_iter is None:
        max_iter = K
    
    # Build dictionary
    D, params = build_chirplet_dictionary(N, fs, Gt, Gf, Gc, sigma)
    M = D.shape[1]
    
    # Normalize
    norms = np.sqrt(np.sum(np.abs(D)**2, axis=0, keepdims=True))
    D_norm = D / np.maximum(norms, 1e-12)
    
    # OMP
    r = s.copy()
    selected_indices = []
    obj_history = []
    
    for k in range(min(max_iter, K)):
        # Correlations
        correlations = np.sum(np.conj(D_norm) * r[:, None], axis=0)
        abs_corr = np.abs(correlations)
        
        # Set already-selected correlations to -inf
        for idx in selected_indices:
            abs_corr[idx] = -1.0
        
        best_idx = int(np.argmax(abs_corr))
        selected_indices.append(best_idx)
        
        # Solve least squares on selected subspace
        D_selected = D_norm[:, np.array(selected_indices)]
        
        # Pseudo-inverse for least squares
        gram = np.dot(np.conj(D_selected.T), D_selected)
        gram_reg = gram + 1e-10 * np.eye(len(selected_indices))
        proj = np.dot(np.conj(D_selected.T), s)
        alpha_ls = np.linalg.solve(gram_reg, proj)
        
        # Update residual
        s_recon = np.dot(D_selected, alpha_ls)
        r = s - s_recon
        
        obj_history.append(float(np.sum(np.abs(r)**2)))
    
    # Final reconstruction
    if selected_indices:
        D_selected = D_norm[:, np.array(selected_indices)]
        gram = np.dot(np.conj(D_selected.T), D_selected)
        gram_reg = gram + 1e-10 * np.eye(len(selected_indices))
        proj = np.dot(np.conj(D_selected.T), s)
        alphas = np.linalg.solve(gram_reg, proj)
        atoms = D_selected
        s_recon = np.dot(D_selected, alphas)
    else:
        atoms = None
        alphas = None
        s_recon = np.zeros_like(s)
    
    residual = s - s_recon
    nmse = compute_nmse(s, s_recon)
    runtime = time.time() - start
    
    return BaselineResult(
        reconstructed=s_recon,
        residual=residual,
        atoms=atoms,
        amplitudes=alphas,
        nmse=nmse,
        runtime=runtime,
        objective_history=np.array(obj_history),
        params={'K': K, 'dictionary_size': M}
    )


def basis_pursuit_ist(s: np.ndarray, K: int, fs: float = 512.0,
                      lambda_bp: float = 0.1, max_iter: int = 1000,
                      tol: float = 1e-6, step_size: Optional[float] = None,
                      Gt: int = 50, Gf: int = 100, Gc: int = 20,
                      sigma: float = 0.02,
                      verbose: bool = False) -> BaselineResult:
    """Basis Pursuit via Iterative Soft Thresholding (IST).
    
    Solves: min_alpha 1/2 ||s - D*alpha||^2 + lambda * ||alpha||_1
    
    Args:
        s: Input signal (N,).
        K: Number of components (for selecting top-K support).
        fs: Sampling rate.
        lambda_bp: L1 regularization parameter.
        max_iter: Maximum IST iterations.
        tol: Convergence tolerance.
        step_size: Step size (auto-computed if None).
        Gt, Gf, Gc: Grid sizes.
        sigma: Time duration.
        verbose: Print progress.
        
    Returns:
        BaselineResult.
    """
    import time
    start = time.time()
    
    N = len(s)
    
    # Build dictionary
    D, params = build_chirplet_dictionary(N, fs, Gt, Gf, Gc, sigma)
    M = D.shape[1]
    
    # Normalize dictionary
    norms = np.sqrt(np.sum(np.abs(D)**2, axis=0, keepdims=True))
    D_norm = D / np.maximum(norms, 1e-12)
    
    # Step size: eta < 1/L where L = ||D^H D||_2
    if step_size is None:
        # Estimate Lipschitz constant via power iteration on D^H D
        v = np.random.randn(M) + 1j * np.random.randn(M)
        v = v / np.linalg.norm(v)
        for _ in range(20):
            v = np.dot(np.conj(D_norm.T), np.dot(D_norm, v))
            v = v / np.linalg.norm(v)
        # L = ||D^H D||_2 = (||D||_2)^2
        L = (np.linalg.norm(np.dot(D_norm, v)) / np.linalg.norm(v)) ** 2
        eta = 0.9 / max(L, 1e-6)
    else:
        eta = step_size
    
    # IST iterations
    alpha = np.zeros(M, dtype=np.complex128)
    obj_history = []
    
    for t in range(max_iter):
        # Gradient step
        residual_signal = s - np.dot(D_norm, alpha)
        grad = -np.dot(np.conj(D_norm.T), residual_signal)
        
        # Soft thresholding
        alpha_new = soft_threshold(alpha - eta * grad, lambda_bp * eta)
        
        # Objective
        res = s - np.dot(D_norm, alpha_new)
        obj = 0.5 * np.sum(np.abs(res)**2) + lambda_bp * np.sum(np.abs(alpha_new))
        obj_history.append(float(obj))
        
        # Check convergence
        if t > 0 and abs(obj_history[-1] - obj_history[-2]) / (abs(obj_history[-2]) + 1e-10) < tol:
            break
        
        alpha = alpha_new
    
    # Select top-K components for reconstruction
    abs_alpha = np.abs(alpha)
    top_k_idx = np.argsort(abs_alpha)[-K:]
    
    # Reconstruct with top K
    mask = np.zeros(M, dtype=bool)
    mask[top_k_idx] = True
    alpha_k = np.where(mask, alpha, 0.0)
    
    s_recon = np.dot(D_norm, alpha_k)
    residual = s - s_recon
    
    # Extract atoms
    selected_atoms = D_norm[:, top_k_idx]
    selected_alphas = alpha[top_k_idx]
    
    nmse = compute_nmse(s, s_recon)
    runtime = time.time() - start
    
    return BaselineResult(
        reconstructed=s_recon,
        residual=residual,
        atoms=selected_atoms,
        amplitudes=selected_alphas,
        nmse=nmse,
        runtime=runtime,
        objective_history=np.array(obj_history),
        params={'K': K, 'lambda': lambda_bp, 'dictionary_size': M}
    )


def soft_threshold(x: np.ndarray, threshold: float) -> np.ndarray:
    """Soft thresholding operator for complex values.
    
    For complex z: S_tau(z) = max(|z| - tau, 0) * z / |z|
    
    Args:
        x: Complex array.
        threshold: Threshold value.
        
    Returns:
        Soft-thresholded array.
    """
    magnitude = np.abs(x)
    scale = np.maximum(magnitude - threshold, 0.0) / np.maximum(magnitude, 1e-12)
    return x * scale


def chirplet_transform(s: np.ndarray, K: int, fs: float = 512.0,
                       c_fixed: Optional[float] = None,
                       Gt: int = 50, Gf: int = 100, Gc: int = 20,
                       sigma: float = 0.02,
                       verbose: bool = False) -> BaselineResult:
    """Standard Chirplet Transform with fixed chirp rate.
    
    Args:
        s: Input signal (N,).
        K: Number of components.
        fs: Sampling rate.
        c_fixed: Fixed chirp rate. If None, find optimal.
        Gt, Gf, Gc: Grid sizes.
        sigma: Time duration.
        verbose: Print progress.
        
    Returns:
        BaselineResult.
    """
    import time
    start = time.time()
    
    N = len(s)
    T = N / fs
    
    # If chirp rate not fixed, find the one with highest energy concentration
    if c_fixed is None:
        c_grid = np.linspace(-fs/T, fs/T, Gc)
        best_energy = -1.0
        best_c = 0.0
        
        for c in c_grid:
            dt = 1.0 / fs
            n = np.arange(N)
            demod = np.exp(-1j * np.pi * c * (n * dt)**2)
            demod_signal = s * demod
            energy = np.sum(np.abs(np.fft.fft(demod_signal))**2)
            if energy > best_energy:
                best_energy = energy
                best_c = c
        
        c_fixed = best_c
    
    # Build dictionary with fixed chirp rate
    t_grid = np.linspace(0.1 * T, 0.9 * T, Gt)
    f_grid = np.linspace(5.0, fs/2 - 5.0, Gf)
    
    atoms_list = []
    for t in t_grid:
        for f in f_grid:
            from .algorithm import chirplet_atom
            atom = chirplet_atom(float(t), float(f), c_fixed, sigma, N, fs)
            atoms_list.append(atom)
    
    D = np.stack(atoms_list, axis=1)
    norms = np.sqrt(np.sum(np.abs(D)**2, axis=0, keepdims=True))
    D_norm = D / np.maximum(norms, 1e-12)
    
    # Select top K atoms
    correlations = np.abs(np.dot(np.conj(D_norm.T), s))
    top_k_idx = np.argsort(correlations)[-K:]
    
    # Least squares on selected atoms
    D_selected = D_norm[:, top_k_idx]
    gram = np.dot(np.conj(D_selected.T), D_selected) + 1e-10 * np.eye(K)
    proj = np.dot(np.conj(D_selected.T), s)
    alphas = np.linalg.solve(gram, proj)
    
    s_recon = np.dot(D_selected, alphas)
    residual = s - s_recon
    
    nmse = compute_nmse(s, s_recon)
    runtime = time.time() - start
    
    return BaselineResult(
        reconstructed=s_recon,
        residual=residual,
        atoms=D_selected,
        amplitudes=alphas,
        nmse=nmse,
        runtime=runtime,
        objective_history=np.array([]),
        params={'K': K, 'c_fixed': c_fixed}
    )


def vmd_decompose(s: np.ndarray, K: int, fs: float = 512.0,
                  alpha: float = 2000.0, tau: float = 0.0,
                  DC: int = 0, init: int = 1, tol: float = 1e-7,
                  max_iter: int = 500,
                  verbose: bool = False) -> BaselineResult:
    """Variational Mode Decomposition (VMD) implementation.
    
    Decomposes a signal into K modes with compact frequency support
    via ADMM.
    
    Reference:
        [15] Dragomiretskiy & Zosso, IEEE Trans. Signal Process., 2014.
    
    Args:
        s: Input signal (N,) - real-valued.
        K: Number of modes.
        fs: Sampling rate.
        alpha: Bandwidth constraint.
        tau: Noise-tolerance.
        DC: Include DC component.
        init: Initialization.
        tol: Convergence tolerance.
        max_iter: Maximum ADMM iterations.
        verbose: Print progress.
        
    Returns:
        BaselineResult.
    """
    import time
    start = time.time()
    
    # VMD operates on real signals
    s_np = np.real(s) if np.iscomplexobj(s) else s.copy()
    
    # Time domain
    T = len(s_np)
    save_T = T
    
    # Spectral domain setup
    freqs = np.arange(-T/2, T/2) * fs / T
    
    # Analytic signal via Hilbert transform
    s_analytic = hilbert(s_np)
    f_hat = np.fft.fftshift(np.fft.fft(s_analytic))
    
    # Mirror spectrum
    f_hat = np.fft.fftshift(f_hat)
    
    # Initialize omega (mode center frequencies)
    omega = np.zeros((max_iter, K))
    if init == 1:
        omega[0, :] = np.linspace(0, 0.5, K)
    
    # Initialize lambda (dual variable)
    lambda_dual = np.zeros(T, dtype=complex)
    
    # Mode spectra
    u_hat = np.zeros((T, K), dtype=complex)
    u_hat_old = u_hat.copy()
    
    # ADMM iterations
    n = 0
    uDiff = tol + 1.0
    obj_history = []
    
    while uDiff > tol and n < max_iter - 1:
        # Update modes
        for k in range(K):
            # Sum of other modes
            sum_u = np.sum(u_hat[:, np.arange(K) != k], axis=1)
            
            # Update u_hat_k
            numerator = f_hat - sum_u + lambda_dual / 2.0
            denominator = 1.0 + alpha * (freqs - omega[n, k])**2
            u_hat[:, k] = numerator / denominator
            
            # Update omega_k
            u_hat_k_norm = np.abs(u_hat[:, k])**2
            denom = np.sum(u_hat_k_norm) + 1e-12
            omega[n + 1, k] = np.sum(freqs * u_hat_k_norm) / denom
        
        # Update dual variable
        sum_u_all = np.sum(u_hat, axis=1)
        lambda_dual = lambda_dual + tau * (sum_u_all - f_hat)
        
        # Convergence check
        uDiff = np.sum(np.abs(u_hat - u_hat_old)**2) / (np.sum(np.abs(u_hat)**2) + 1e-12)
        u_hat_old = u_hat.copy()
        
        obj_history.append(float(uDiff))
        
        n += 1
    
    # Reconstruct modes
    modes = np.zeros((T, K))
    for k in range(K):
        u_k = np.fft.ifft(np.fft.ifftshift(u_hat[:, k]))
        modes[:, k] = np.real(u_k)
    
    # Reconstructed signal
    s_recon = np.sum(modes, axis=1)
    residual = s_np - s_recon
    
    # NMSE
    nmse = compute_nmse(np.array(s_np), s_recon)
    runtime = time.time() - start
    
    return BaselineResult(
        reconstructed=s_recon,
        residual=residual,
        atoms=None,
        amplitudes=None,
        nmse=nmse,
        runtime=runtime,
        objective_history=np.array(obj_history),
        params={'K': K, 'alpha': alpha, 'ADMM_iter': n}
    )


def compute_nmse(s_true: np.ndarray, s_recon: np.ndarray) -> float:
    """Compute Normalized Mean-Square Error in dB.
    
    NMSE(dB) = 10 * log10( ||s - s_recon||^2 / ||s||^2 )
    
    Args:
        s_true: Original signal.
        s_recon: Reconstructed signal.
        
    Returns:
        NMSE in dB.
    """
    signal_power = np.sum(np.abs(s_true)**2)
    error_power = np.sum(np.abs(s_true - s_recon)**2)
    nmse_linear = error_power / (signal_power + 1e-12)
    return float(10.0 * np.log10(nmse_linear + 1e-12))
