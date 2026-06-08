"""
Unit tests for RCP implementation.

Tests the core algorithm, baselines, and data generation to ensure
correctness and consistency with paper results.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest


class TestManifold:
    """Test Stiefel manifold operations."""
    
    def test_tangent_projection(self):
        """Test that tangent projection produces valid tangent vectors."""
        from src.rcp.manifold import StiefelManifold
        
        manifold = StiefelManifold(N=16, K=3)
        U = manifold.random_point(seed=42)
        
        # Random vector
        xi = np.random.randn(16, 3) + 1j * np.random.randn(16, 3)
        
        # Project to tangent space
        xi_tangent = manifold.proj_tangent(U, xi)
        
        # Check orthogonality: Re(<u_k, xi_k>) = 0 for all k
        inners = np.real(np.sum(np.conj(U) * xi_tangent, axis=0))
        assert np.allclose(inners, 0, atol=1e-10)
    
    def test_polar_retraction(self):
        """Test that polar retraction stays on the manifold."""
        from src.rcp.manifold import StiefelManifold, polar_retraction
        
        manifold = StiefelManifold(N=16, K=3)
        U = manifold.random_point(seed=42)
        xi = np.random.randn(16, 3) + 1j * np.random.randn(16, 3)
        xi = manifold.proj_tangent(U, xi)
        
        U_new = polar_retraction(U, xi)
        
        # Check unit norm
        norms = np.sqrt(np.sum(np.abs(U_new)**2, axis=0))
        assert np.allclose(norms, 1.0, atol=1e-10)
    
    def test_random_point(self):
        """Test random point generation on manifold."""
        from src.rcp.manifold import StiefelManifold
        
        manifold = StiefelManifold(N=16, K=3)
        U = manifold.random_point(seed=42)
        
        assert U.shape == (16, 3)
        assert manifold.check_point(U)


class TestChirpletAtom:
    """Test chirplet atom generation."""
    
    def test_atom_normalization(self):
        """Test that generated atoms have unit norm."""
        from src.rcp.algorithm import chirplet_atom
        
        atom = chirplet_atom(t=0.1, f=50.0, c=10.0, sigma=0.02, N=512, fs=512)
        
        norm = np.sqrt(np.sum(np.abs(atom)**2))
        assert np.isclose(norm, 1.0, atol=1e-10)
    
    def test_atom_properties(self):
        """Test basic properties of chirplet atoms."""
        from src.rcp.algorithm import chirplet_atom
        
        atom = chirplet_atom(t=0.25, f=100.0, c=0.0, sigma=0.02, N=512, fs=512)
        
        # Should be complex
        assert np.iscomplexobj(atom)
        
        # Should have correct length
        assert len(atom) == 512


class TestRCPDecomposition:
    """Test RCP decomposition algorithm."""
    
    def test_basic_decomposition(self):
        """Test basic RCP decomposition on synthetic signal."""
        from src.rcp.algorithm import rcp_decompose
        from src.data.synthetic import generate_multi_component_chirp
        
        components = generate_multi_component_chirp(N=128, fs=128, K=2, snr_db=20, seed=42)
        s = components.noisy_signal
        
        result = rcp_decompose(s, K=2, fs=128, max_iter=50, step_size=0.01, seed=42)
        
        # Should achieve reasonable NMSE
        assert result.nmse < -10.0  # At least 10 dB reduction
        assert result.iterations <= 50
    
    def test_reconstruction_shape(self):
        """Test that reconstruction has correct shape."""
        from src.rcp.algorithm import rcp_decompose
        from src.data.synthetic import generate_multi_component_chirp
        
        components = generate_multi_component_chirp(N=128, fs=128, K=2, snr_db=20, seed=42)
        s = components.noisy_signal
        
        result = rcp_decompose(s, K=2, fs=128, max_iter=30, step_size=0.01, seed=42)
        
        assert len(result.reconstructed) == len(s)
        assert len(result.residual) == len(s)
        assert result.U.shape == (128, 2)
        assert len(result.alpha) == 2


class TestBaselines:
    """Test baseline methods."""
    
    def test_matching_pursuit(self):
        """Test MP runs without errors."""
        from src.rcp.baselines import matching_pursuit
        from src.data.synthetic import generate_multi_component_chirp
        
        components = generate_multi_component_chirp(N=128, fs=128, K=2, snr_db=20, seed=42)
        s = components.noisy_signal
        
        result = matching_pursuit(s, K=2, fs=128, Gt=10, Gf=10, Gc=3)
        
        assert len(result.reconstructed) == len(s)
        assert not np.isnan(result.nmse)
    
    def test_orthogonal_matching_pursuit(self):
        """Test OMP runs without errors."""
        from src.rcp.baselines import orthogonal_matching_pursuit
        from src.data.synthetic import generate_multi_component_chirp
        
        components = generate_multi_component_chirp(N=128, fs=128, K=2, snr_db=20, seed=42)
        s = components.noisy_signal
        
        result = orthogonal_matching_pursuit(s, K=2, fs=128, Gt=10, Gf=10, Gc=3)
        
        assert len(result.reconstructed) == len(s)
        assert not np.isnan(result.nmse)
    
    def test_vmd(self):
        """Test VMD runs without errors."""
        from src.rcp.baselines import vmd_decompose
        from src.data.synthetic import generate_multi_component_chirp
        
        components = generate_multi_component_chirp(N=128, fs=128, K=2, snr_db=20, seed=42)
        s = np.real(components.noisy_signal)
        
        result = vmd_decompose(s, K=2, fs=128, max_iter=100)
        
        assert len(result.reconstructed) == len(s)
        assert not np.isnan(result.nmse)


class TestSyntheticData:
    """Test synthetic data generation."""
    
    def test_signal_generation(self):
        """Test multi-component chirp signal generation."""
        from src.data.synthetic import generate_multi_component_chirp
        
        components = generate_multi_component_chirp(N=256, fs=256, K=3, snr_db=10, seed=42)
        
        assert len(components.signal) == 256
        assert len(components.noisy_signal) == 256
        assert len(components.noise) == 256
        assert components.components.shape == (256, 3)
        assert len(components.parameters) == 3
    
    def test_snr_control(self):
        """Test that SNR is approximately correct."""
        from src.data.synthetic import generate_multi_component_chirp
        from src.utils.metrics import compute_snr
        
        components = generate_multi_component_chirp(N=256, fs=256, K=2, snr_db=15, seed=42)
        
        actual_snr = compute_snr(components.signal, components.noise)
        assert abs(actual_snr - 15.0) < 2.0  # Allow 2 dB tolerance


class testMetrics:
    """Test evaluation metrics."""
    
    def test_nmse(self):
        """Test NMSE computation."""
        from src.utils.metrics import compute_nmse
        
        s = np.ones(100)
        s_recon = s + 0.1 * np.random.randn(100)
        
        nmse = compute_nmse(s, s_recon)
        
        # NMSE should be negative (in dB) for reasonable reconstruction
        assert nmse < 0
        assert not np.isnan(nmse)
    
    def test_correlation(self):
        """Test correlation computation."""
        from src.utils.metrics import compute_correlation
        
        s = np.random.randn(100) + 1j * np.random.randn(100)
        
        # Perfect reconstruction should give correlation = 1
        corr = compute_correlation(s, s)
        assert np.isclose(corr, 1.0, atol=1e-10)
        
        # Uncorrelated signals should give low correlation
        s2 = np.random.randn(100) + 1j * np.random.randn(100)
        corr2 = compute_correlation(s, s2)
        assert corr2 < 0.5


if __name__ == '__main__':
    # Run tests with pytest if available, otherwise use basic assertions
    try:
        pytest.main([__file__, '-v'])
    except ImportError:
        print("pytest not available, running basic tests...")
        
        test_manifold = TestManifold()
        test_manifold.test_tangent_projection()
        print("  test_tangent_projection: PASSED")
        test_manifold.test_polar_retraction()
        print("  test_polar_retraction: PASSED")
        test_manifold.test_random_point()
        print("  test_random_point: PASSED")
        
        test_atom = TestChirpletAtom()
        test_atom.test_atom_normalization()
        print("  test_atom_normalization: PASSED")
        test_atom.test_atom_properties()
        print("  test_atom_properties: PASSED")
        
        test_rcp = TestRCPDecomposition()
        test_rcp.test_basic_decomposition()
        print("  test_basic_decomposition: PASSED")
        test_rcp.test_reconstruction_shape()
        print("  test_reconstruction_shape: PASSED")
        
        test_baseline = TestBaselines()
        test_baseline.test_matching_pursuit()
        print("  test_matching_pursuit: PASSED")
        test_baseline.test_orthogonal_matching_pursuit()
        print("  test_orthogonal_matching_pursuit: PASSED")
        test_baseline.test_vmd()
        print("  test_vmd: PASSED")
        
        test_data = TestSyntheticData()
        test_data.test_signal_generation()
        print("  test_signal_generation: PASSED")
        test_data.test_snr_control()
        print("  test_snr_control: PASSED")
        
        test_metrics = testMetrics()
        test_metrics.test_nmse()
        print("  test_nmse: PASSED")
        test_metrics.test_correlation()
        print("  test_correlation: PASSED")
        
        print("\nAll tests PASSED!")
