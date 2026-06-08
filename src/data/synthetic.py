"""
Synthetic Chirp Signal Generation.

This module provides functions for generating synthetic multi-component
chirp signals with additive white Gaussian noise, used for evaluating
the chirplet decomposition algorithms.

The signal model is:
    s[n] = sum_{k=1}^K alpha_k * psi(theta_k)[n] + epsilon[n]

where psi(theta_k) are chirplet atoms and epsilon[n] ~ CN(0, sigma^2).
"""

import numpy as np
from typing import Tuple, Optional, NamedTuple, List


class ChirpParameters(NamedTuple):
    """Parameters for a single chirplet component."""
    amplitude: complex
    t: float
    f: float
    c: float
    sigma: float
    phi0: float = 0.0


class SignalComponents(NamedTuple):
    """Decomposed signal components."""
    signal: np.ndarray
    noisy_signal: np.ndarray
    noise: np.ndarray
    components: np.ndarray
    parameters: List[ChirpParameters]
    snr_db: float


def generate_chirp_signal(t_center: float, f_center: float, 
                          chirp_rate: float, sigma: float,
                          N: int, fs: float,
                          amplitude: complex = 1.0,
                          phi0: float = 0.0) -> np.ndarray:
    """Generate a single chirplet signal component.
    
    Creates a Gaussian chirplet atom:
        psi[n] = A * exp(-(n*dt - t)^2/(2*sigma^2)) * 
                 exp(j*(2*pi*f*n*dt + pi*c*(n*dt)^2 + phi0))
    
    Args:
        t_center: Time center in seconds.
        f_center: Frequency center in Hz.
        chirp_rate: Chirp rate in Hz/s.
        sigma: Gaussian envelope width in seconds.
        N: Number of samples.
        fs: Sampling rate in Hz.
        amplitude: Complex amplitude.
        phi0: Initial phase in radians.
        
    Returns:
        Complex chirplet signal of length N.
    """
    dt = 1.0 / fs
    n = np.arange(N)
    t = n * dt
    
    # Gaussian envelope
    envelope = np.exp(-(t - t_center)**2 / (2 * sigma**2))
    
    # Instantaneous phase
    phase = 2 * np.pi * f_center * t + np.pi * chirp_rate * t**2 + phi0
    
    # Complex chirplet
    chirplet = amplitude * envelope * np.exp(1j * phase)
    
    return chirplet


def generate_multi_component_chirp(
    N: int = 512,
    fs: float = 512.0,
    K: int = 3,
    snr_db: float = 10.0,
    seed: Optional[int] = None,
    t_centers: Optional[List[float]] = None,
    f_centers: Optional[List[float]] = None,
    chirp_rates: Optional[List[float]] = None,
    sigmas: Optional[List[float]] = None,
    amplitudes: Optional[List[complex]] = None,
) -> SignalComponents:
    """Generate a multi-component chirp signal with AWGN.
    
    Args:
        N: Signal length in samples.
        fs: Sampling rate in Hz.
        K: Number of chirplet components.
        snr_db: Signal-to-noise ratio in dB.
        seed: Random seed. If None, uses fixed seed.
        t_centers: Optional list of time centers (seconds).
        f_centers: Optional list of frequency centers (Hz).
        chirp_rates: Optional list of chirp rates (Hz/s).
        sigmas: Optional list of time duration parameters (seconds).
        amplitudes: Optional list of complex amplitudes.
        
    Returns:
        SignalComponents with signal, noise, and parameters.
    """
    rng = np.random.default_rng(seed)
    
    T = N / fs
    dt = 1.0 / fs
    
    # Default parameters if not provided
    if t_centers is None:
        t_centers = [float(0.1 * T + 0.8 * T * rng.random()) for _ in range(K)]
    
    if f_centers is None:
        f_centers = [float(20 + (fs/2 - 40) * rng.random()) for _ in range(K)]
    
    if chirp_rates is None:
        c_max = fs / T
        chirp_rates = [float(c_max * (2 * rng.random() - 1)) for _ in range(K)]
    
    if sigmas is None:
        sigmas = [0.02] * K
    
    if amplitudes is None:
        amplitudes = [complex(0.5 + rng.random(), 0.5 + rng.random()) for _ in range(K)]
    
    assert len(t_centers) == K
    assert len(f_centers) == K
    assert len(chirp_rates) == K
    assert len(sigmas) == K
    assert len(amplitudes) == K
    
    # Generate each component
    components = []
    params = []
    signal = np.zeros(N, dtype=np.complex128)
    
    for k in range(K):
        comp = generate_chirp_signal(
            t_center=t_centers[k],
            f_center=f_centers[k],
            chirp_rate=chirp_rates[k],
            sigma=sigmas[k],
            N=N,
            fs=fs,
            amplitude=amplitudes[k],
        )
        components.append(comp)
        signal = signal + comp
        
        params.append(ChirpParameters(
            amplitude=amplitudes[k],
            t=t_centers[k],
            f=f_centers[k],
            c=chirp_rates[k],
            sigma=sigmas[k],
        ))
    
    components_array = np.stack(components, axis=1)
    
    # Add AWGN at specified SNR
    signal_power = np.sum(np.abs(signal)**2) / N
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    noise_std = np.sqrt(noise_power / 2)
    
    noise_real = rng.standard_normal(N) * noise_std
    noise_imag = rng.standard_normal(N) * noise_std
    noise = noise_real + 1j * noise_imag
    
    noisy_signal = signal + noise
    
    return SignalComponents(
        signal=signal,
        noisy_signal=noisy_signal,
        noise=noise,
        components=components_array,
        parameters=params,
        snr_db=snr_db,
    )


def add_noise(signal: np.ndarray, snr_db: float, 
              seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Add AWGN to a signal at a specified SNR.
    
    Args:
        signal: Clean signal (N,).
        snr_db: Desired SNR in dB.
        seed: Random seed.
        
    Returns:
        (noisy_signal, noise) tuple.
    """
    rng = np.random.default_rng(seed)
    N = len(signal)
    signal_power = np.sum(np.abs(signal)**2) / N
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    noise_std = np.sqrt(noise_power / 2)
    
    noise_real = rng.standard_normal(N) * noise_std
    noise_imag = rng.standard_normal(N) * noise_std
    noise = noise_real + 1j * noise_imag
    
    return signal + noise, noise


class SyntheticChirpDataset:
    """Dataset of synthetic multi-component chirp signals."""
    
    def __init__(self, N: int = 512, fs: float = 512.0,
                 K_range: Tuple[int, int] = (1, 6),
                 snr_range: Tuple[float, float] = (-10, 20),
                 num_samples: int = 50,
                 seed: int = 42):
        self.N = N
        self.fs = fs
        self.K_range = K_range
        self.snr_range = snr_range
        self.num_samples = num_samples
        self.seed = seed
        self.rng = np.random.default_rng(seed)
    
    def generate(self, K: Optional[int] = None, 
                 snr_db: Optional[float] = None,
                 num: Optional[int] = None) -> List[SignalComponents]:
        """Generate a batch of synthetic signals."""
        if num is None:
            num = self.num_samples
        
        samples = []
        for i in range(num):
            k = K if K is not None else int(
                self.rng.integers(self.K_range[0], self.K_range[1] + 1)
            )
            
            snr = snr_db if snr_db is not None else float(
                self.snr_range[0] + (self.snr_range[1] - self.snr_range[0]) * 
                self.rng.random()
            )
            
            comp = generate_multi_component_chirp(
                N=self.N, fs=self.fs, K=k, snr_db=snr, 
                seed=int(self.rng.integers(0, 2**31))
            )
            samples.append(comp)
        
        return samples
    
    def generate_fixed_conditions(self, snr_levels: List[float],
                                   K_values: List[int],
                                   num_per_condition: int = 50
                                   ) -> dict:
        """Generate signals for a grid of (K, SNR) conditions."""
        results = {}
        for K in K_values:
            for snr in snr_levels:
                samples = self.generate(K=K, snr_db=snr, num=num_per_condition)
                results[(K, snr)] = samples
        return results


def generate_quadratic_chirp(N: int, fs: float, 
                              f0: float, f1: float, 
                              quadratic_term: float = 0.0,
                              amplitude: float = 1.0) -> np.ndarray:
    """Generate a quadratic chirp signal.
    
    Args:
        N: Signal length.
        fs: Sampling rate.
        f0: Start frequency.
        f1: End frequency.
        quadratic_term: Quadratic frequency modulation.
        amplitude: Signal amplitude.
        
    Returns:
        Quadratic chirp signal.
    """
    dt = 1.0 / fs
    t = np.arange(N) * dt
    T = N / fs
    
    tau = t / T
    freq = f0 + (f1 - f0) * tau + quadratic_term * tau**2
    phase = 2 * np.pi * np.cumsum(freq) * dt
    
    return amplitude * np.exp(1j * phase)


def generate_bat_echolocation_like(N: int = 512, fs: float = 512.0,
                                    seed: Optional[int] = None) -> SignalComponents:
    """Generate a synthetic signal mimicking bat echolocation calls.
    
    Args:
        N: Signal length.
        fs: Sampling rate.
        seed: Random seed.
        
    Returns:
        SignalComponents mimicking bat echolocation.
    """
    rng = np.random.default_rng(seed)
    T = N / fs
    
    # Fundamental component: downward sweep
    f0_fund = float(80 + 40 * rng.random())
    f1_fund = f0_fund * 0.5
    
    t_center = T * 0.3
    sigma = 0.015
    
    # Fundamental
    amp_fund = complex(1.0, 0.0)
    fund = generate_chirp_signal(t_center, (f0_fund + f1_fund) / 2, 
                                  (f1_fund - f0_fund) / T, sigma, N, fs, 
                                  amp_fund)
    
    # Second harmonic
    amp_h2 = complex(0.5, 0.0)
    h2 = generate_chirp_signal(t_center, (f0_fund + f1_fund), 
                                2 * (f1_fund - f0_fund) / T, sigma * 0.8, 
                                N, fs, amp_h2)
    
    # Third harmonic
    amp_h3 = complex(0.25, 0.0)
    h3 = generate_chirp_signal(t_center, 1.5 * (f0_fund + f1_fund), 
                                3 * (f1_fund - f0_fund) / T, sigma * 0.6, 
                                N, fs, amp_h3)
    
    signal = fund + h2 + h3
    components = np.stack([fund, h2, h3], axis=1)
    
    params = [
        ChirpParameters(amp_fund, t_center, (f0_fund + f1_fund) / 2, 
                       (f1_fund - f0_fund) / T, sigma),
        ChirpParameters(amp_h2, t_center, (f0_fund + f1_fund), 
                       2 * (f1_fund - f0_fund) / T, sigma * 0.8),
        ChirpParameters(amp_h3, t_center, 1.5 * (f0_fund + f1_fund), 
                       3 * (f1_fund - f0_fund) / T, sigma * 0.6),
    ]
    
    # Add noise at 10 dB SNR
    noisy_signal, noise = add_noise(signal, 10.0, int(rng.integers(0, 2**31)))
    
    return SignalComponents(
        signal=signal,
        noisy_signal=noisy_signal,
        noise=noise,
        components=components,
        parameters=params,
        snr_db=10.0,
    )
