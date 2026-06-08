"""
Riemannian Chirplet Pursuit (RCP) Algorithm.

This module implements the main RCP algorithm for adaptive chirplet
decomposition via Riemannian gradient descent on the product Stiefel 
manifold St(N, 1)^K.

The algorithm solves:
    min_{U in M} f(U) = 1/2 ||s - U U^H s||^2 + lambda ||U^H s||_1

where M = St(N, 1)^K is the product Stiefel manifold.

Implemented in NumPy (the paper used MATLAB).

References:
    [1] Edelman et al., SIAM J. Matrix Anal. Appl., 1998.
    [2] Absil et al., "Optimization Algorithms on Matrix Manifolds," 2009.
    [3] Boumal, "An Introduction to Optimization on Smooth Manifolds," 2023.
"""

import numpy as np
from typing import NamedTuple, Tuple, Optional, Dict, Any
import time

from .manifold import StiefelManifold, polar_retraction, riemannian_gradient


class RCPState(NamedTuple):
    """State of the RCP algorithm at iteration t."""
    U: np.ndarray
    alpha: np.ndarray
    objective: float
    grad_norm: float
    step_size: float
    iteration: int


class RCPResult(NamedTuple):
    """Complete result of RCP decomposition."""
    U: np.ndarray
    alpha: np.ndarray
    reconstructed: np.ndarray
    residual: np.ndarray
    objective_history: np.ndarray
    grad_norm_history: np.ndarray
    nmse: float
    converged: bool
    iterations: int
    runtime: float
    state: RCPState


def chirplet_atom(t: float, f: float, c: float, sigma: float,
                  N: int, fs: float, phi0: float = 0.0) -> np.ndarray:
    """Generate a normalized Gaussian chirplet atom.
    
    psi_theta(n) = exp(-(n*dt - t)^2 / (2*sigma^2)) * exp(j*2*pi*f*n*dt) 
                   * exp(j*pi*c*(n*dt)^2) * exp(j*phi0) / (pi*sigma^2)^{1/4}
    
    Args:
        t: Time center (seconds).
        f: Frequency center (Hz).
        c: Chirp rate (Hz/s).
        sigma: Time duration parameter (seconds).
        N: Signal length (samples).
        fs: Sampling rate (Hz).
        phi0: Phase reference (radians).
        
    Returns:
        Normalized complex chirplet atom of length N.
    """
    dt = 1.0 / fs
    n = np.arange(N)
    
    # Gaussian envelope
    time_diff = n * dt - t
    envelope = np.exp(-time_diff**2 / (2 * sigma**2))
    
    # Phase
    phase = 2 * np.pi * f * n * dt + np.pi * c * (n * dt)**2 + phi0
    
    # Normalization
    norm = (np.pi * sigma**2) ** 0.25
    atom = envelope * np.exp(1j * phase) / norm
    
    # Normalize to unit norm
    atom_norm = np.sqrt(np.sum(np.abs(atom)**2))
    return atom / max(atom_norm, 1e-12)


def objective_function(U: np.ndarray, s: np.ndarray, 
                       lambda_reg: float) -> float:
    """Evaluate the RCP objective function.
    
    f(U) = 1/2 ||s - U U^H s||^2 + lambda ||U^H s||_1
    
    Args:
        U: Chirplet atoms (N, K), each column on the unit sphere.
        s: Input signal (N,).
        lambda_reg: Sparsity regularization parameter.
        
    Returns:
        Objective value (scalar).
    """
    alpha = np.sum(np.conj(U) * s[:, None], axis=0)
    s_recon = np.dot(U, alpha)
    residual = s - s_recon
    fidelity = 0.5 * np.sum(np.abs(residual)**2)
    sparsity = lambda_reg * np.sum(np.abs(alpha))
    return float(fidelity + sparsity)


def euclidean_gradient(U: np.ndarray, s: np.ndarray, 
                       lambda_reg: float) -> np.ndarray:
    """Compute the Euclidean gradient of the objective.
    
    For the k-th atom:
        nabla_{u_k} f = -(s - U U^H s)(u_k^H s) + lambda * sign(u_k^H s) * s
    
    Args:
        U: Current atoms (N, K).
        s: Input signal (N,).
        lambda_reg: Regularization parameter.
        
    Returns:
        Euclidean gradient (N, K).
    """
    alpha = np.sum(np.conj(U) * s[:, None], axis=0)
    residual = s - np.dot(U, alpha)
    
    # Gradient components
    grad_fidelity = -residual[:, None] * np.conj(alpha)[None, :]
    
    sign_alpha = np.where(
        np.abs(alpha) > 1e-12,
        alpha / np.abs(alpha),
        0.0
    )
    grad_sparsity = lambda_reg * s[:, None] * sign_alpha[None, :]
    
    return grad_fidelity + grad_sparsity


def riemannian_gradient_rcp(U: np.ndarray, s: np.ndarray, 
                            lambda_reg: float, N: int, K: int) -> np.ndarray:
    """Compute the Riemannian gradient for RCP.
    
    Args:
        U: Current atoms (N, K).
        s: Input signal (N,).
        lambda_reg: Regularization parameter.
        N: Signal dimension.
        K: Number of components.
        
    Returns:
        Riemannian gradient (N, K).
    """
    euclid_grad = euclidean_gradient(U, s, lambda_reg)
    manifold = StiefelManifold(N, K)
    return riemannian_gradient(manifold, U, euclid_grad)


class RCPAlgorithm:
    """Riemannian Chirplet Pursuit algorithm.
    
    Implements Riemannian gradient descent on the product Stiefel manifold
    for adaptive chirplet decomposition.
    
    Attributes:
        N: Signal length.
        K: Number of components.
        lambda_reg: Sparsity regularization.
        max_iter: Maximum iterations.
        step_size: Fixed step size (if None, auto-tuned).
        tol_obj: Objective tolerance.
        tol_grad: Gradient norm tolerance.
        verbose: Print progress.
    """
    
    def __init__(self, N: int, K: int, lambda_reg: float = 0.01,
                 max_iter: int = 1000, step_size: Optional[float] = None,
                 tol_obj: float = 1e-6, tol_grad: float = 1e-8,
                 verbose: bool = False):
        self.N = N
        self.K = K
        self.lambda_reg = lambda_reg
        self.max_iter = max_iter
        self.step_size = step_size
        self.tol_obj = tol_obj
        self.tol_grad = tol_grad
        self.verbose = verbose
        self.manifold = StiefelManifold(N, K)
    
    def init_from_grid(self, s: np.ndarray, fs: float,
                       Gt: int = 50, Gf: int = 100, Gc: int = 20,
                       sigma: float = 0.02) -> np.ndarray:
        """Initialize atoms using grid search.
        
        Search over a coarse grid of (t, f, c) parameters and select
        the K atoms with highest correlation with the residual.
        
        Uses FFT-based acceleration for O(N log N) per chirp rate evaluation.
        
        Args:
            s: Input signal (N,).
            fs: Sampling rate.
            Gt: Number of time grid points.
            Gf: Number of frequency grid points.
            Gc: Number of chirp rate grid points.
            sigma: Time duration for generated atoms.
            
        Returns:
            Initial atoms (N, K).
        """
        N = self.N
        T = N / fs
        dt = 1.0 / fs
        
        # Grid definitions
        t_grid = np.linspace(0.1 * T, 0.9 * T, Gt)
        f_grid = np.linspace(5.0, fs / 2 - 5.0, Gf)
        c_max = fs / T
        c_grid = np.linspace(-c_max, c_max, Gc)
        
        best_atoms = []
        residual = s.copy()
        
        for k in range(self.K):
            max_corr = -1.0
            best_atom = None
            
            # Search over chirp rates with FFT acceleration
            for c in c_grid:
                # Demodulate by chirp rate
                n = np.arange(N)
                demod = np.exp(-1j * np.pi * c * (n * dt)**2)
                demod_signal = residual * demod
                
                # FFT for frequency search
                fft_vals = np.fft.fft(demod_signal)
                freqs = np.fft.fftfreq(N, dt)
                
                # Find best frequency in valid range
                abs_fft = np.abs(fft_vals)
                valid_idx = (freqs >= 0) & (freqs <= fs / 2)
                abs_fft[~valid_idx] = -1.0
                
                # Top frequencies
                top_indices = np.argsort(abs_fft)[-min(10, Gf):][::-1]
                
                for fi in top_indices:
                    f_val = freqs[fi]
                    if f_val < 0 or f_val > fs / 2:
                        continue
                    
                    # Search over time centers (sample subset)
                    for t_val in t_grid[::max(1, Gt // 10)]:
                        atom = chirplet_atom(t_val, f_val, float(c), sigma, N, fs)
                        corr = np.abs(np.sum(np.conj(atom) * residual))
                        
                        if corr > max_corr:
                            max_corr = corr
                            best_atom = atom
            
            if best_atom is None:
                # Random initialization as fallback
                rng = np.random.default_rng(k + 42)
                best_atom = self.manifold.random_point(rng)[:, 0]
            
            best_atoms.append(best_atom)
            
            # Update residual
            alpha_k = np.sum(np.conj(best_atom) * residual)
            residual = residual - alpha_k * best_atom
        
        return np.stack(best_atoms, axis=1)
    
    def init_random(self, seed: int = 42) -> np.ndarray:
        """Random initialization on the manifold.
        
        Args:
            seed: Random seed.
            
        Returns:
            Random atoms (N, K).
        """
        return self.manifold.random_point(seed)
    
    def step(self, U: np.ndarray, s: np.ndarray, 
             eta: float) -> Tuple[np.ndarray, float, float]:
        """Perform one Riemannian gradient descent step.
        
        Args:
            U: Current atoms (N, K).
            s: Input signal (N,).
            eta: Step size.
            
        Returns:
            (U_new, obj_val, grad_norm) after the step.
        """
        grad = riemannian_gradient_rcp(U, s, self.lambda_reg, self.N, self.K)
        U_new = polar_retraction(U, -eta * grad)
        obj_val = objective_function(U_new, s, self.lambda_reg)
        
        grad_new = riemannian_gradient_rcp(U_new, s, self.lambda_reg, self.N, self.K)
        grad_norm = self.manifold.norm(U_new, grad_new)
        
        return U_new, obj_val, grad_norm
    
    def solve(self, s: np.ndarray, U_init: Optional[np.ndarray] = None,
              fs: float = 512.0, seed: int = 42,
              return_history: bool = True) -> RCPResult:
        """Run the complete RCP algorithm.
        
        Args:
            s: Input signal (N,).
            U_init: Initial atoms (N, K). If None, use grid initialization.
            fs: Sampling rate.
            seed: Random seed for initialization.
            return_history: Whether to record convergence history.
            
        Returns:
            RCPResult with decomposition results.
        """
        start_time = time.time()
        
        # Initialization
        if U_init is None:
            try:
                U = self.init_from_grid(s, fs)
            except Exception:
                U = self.init_random(seed)
        else:
            U = U_init.copy()
        
        # Determine step size
        if self.step_size is not None:
            eta = self.step_size
        else:
            signal_norm_sq = np.sum(np.abs(s)**2)
            L = signal_norm_sq + self.lambda_reg * np.sqrt(float(self.N))
            mu = 1.0 / self.K
            eta = mu / (L**2 + 1e-10)
            eta = float(np.clip(eta, 1e-6, 0.1))
        
        obj_history = []
        grad_history = []
        
        converged = False
        obj_val = float('inf')
        grad_norm = float('inf')
        
        for t in range(self.max_iter):
            # Compute gradient
            grad = riemannian_gradient_rcp(U, s, self.lambda_reg, self.N, self.K)
            grad_norm = self.manifold.norm(U, grad)
            
            # Evaluate objective
            obj_val = objective_function(U, s, self.lambda_reg)
            
            if return_history:
                obj_history.append(obj_val)
                grad_history.append(grad_norm)
            
            # Check convergence
            if grad_norm < self.tol_grad:
                converged = True
                if self.verbose:
                    print(f"Converged at iteration {t}: grad_norm = {grad_norm:.2e}")
                break
            
            if t > 0 and return_history:
                rel_change = abs(obj_history[-1] - obj_history[-2]) / \
                            (abs(obj_history[-2]) + 1e-10)
                if rel_change < self.tol_obj:
                    converged = True
                    if self.verbose:
                        print(f"Converged at iteration {t}: rel_change = {rel_change:.2e}")
                    break
            
            # Simple backtracking line search
            eta_step = eta
            for _ in range(5):
                U_trial = polar_retraction(U, -eta_step * grad)
                obj_trial = objective_function(U_trial, s, self.lambda_reg)
                if obj_trial < obj_val - 0.1 * eta_step * grad_norm**2:
                    break
                eta_step *= 0.5
            
            # Update
            U = polar_retraction(U, -eta_step * grad)
        
        runtime = time.time() - start_time
        
        # Extract amplitudes and compute reconstruction
        alpha = np.sum(np.conj(U) * s[:, None], axis=0)
        s_recon = np.dot(U, alpha)
        residual = s - s_recon
        
        # NMSE in dB
        signal_power = np.sum(np.abs(s)**2)
        noise_power = np.sum(np.abs(residual)**2)
        nmse = 10.0 * np.log10(noise_power / (signal_power + 1e-12))
        
        state = RCPState(
            U=U,
            alpha=alpha,
            objective=float(obj_val),
            grad_norm=float(grad_norm),
            step_size=float(eta),
            iteration=t + 1
        )
        
        obj_array = np.array(obj_history) if return_history else np.array([])
        grad_array = np.array(grad_history) if return_history else np.array([])
        
        return RCPResult(
            U=U,
            alpha=alpha,
            reconstructed=s_recon,
            residual=residual,
            objective_history=obj_array,
            grad_norm_history=grad_array,
            nmse=float(nmse),
            converged=converged,
            iterations=t + 1,
            runtime=runtime,
            state=state
        )


def rcp_decompose(s: np.ndarray, K: int, fs: float = 512.0,
                  lambda_reg: float = 0.01, max_iter: int = 1000,
                  step_size: Optional[float] = None,
                  tol_obj: float = 1e-6, tol_grad: float = 1e-8,
                  seed: int = 42,
                  verbose: bool = False) -> RCPResult:
    """Convenience function for RCP decomposition.
    
    Args:
        s: Input signal (N,).
        K: Number of chirplet components.
        fs: Sampling rate (Hz).
        lambda_reg: Sparsity regularization.
        max_iter: Maximum iterations.
        step_size: Step size (auto if None).
        tol_obj: Objective convergence tolerance.
        tol_grad: Gradient norm tolerance.
        seed: Random seed.
        verbose: Print progress.
        
    Returns:
        RCPResult with full decomposition.
    """
    N = len(s)
    algo = RCPAlgorithm(
        N=N, K=K, lambda_reg=lambda_reg,
        max_iter=max_iter, step_size=step_size,
        tol_obj=tol_obj, tol_grad=tol_grad,
        verbose=verbose
    )
    return algo.solve(s, fs=fs, seed=seed)
