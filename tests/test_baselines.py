import numpy as np
import pytest
from scipy.signal import hilbert

from rcp.atoms import chirplet_atom
from rcp.baselines import bp_ista, mp, omp, vmd
from rcp.baselines.bp import build_dictionary, soft_threshold
from rcp.constants import N
from rcp.metrics import nmse_db


@pytest.fixture(scope="module")
def target():
    s = chirplet_atom(0.4, 60.0, 80.0, 0.1) + 0.7 * chirplet_atom(0.7, 130.0, -60.0, 0.1)
    return s / np.linalg.norm(s)


def test_omp_residual_decreases(grids, target):
    _, _, _, hist = omp(target, 4, grids.t_omp, grids.c, grids.f_omp, 0.1)
    assert np.all(np.diff(hist) <= 1e-12)


def test_omp_reconstructs_two_atom_signal(grids, target):
    s_hat, theta, alpha, _ = omp(target, 2, grids.t_omp, grids.c, grids.f_omp, 0.1)
    assert theta.shape == (2, 3) and alpha.shape == (2,)
    assert nmse_db(target, s_hat) < -4.0


def test_mp_residual_decreases(grids, target):
    _, atoms, amps, hist = mp(target, 4, grids.t_rcp, grids.c, grids.f_rcp, 0.1)
    assert len(atoms) == 4 and len(amps) == 4
    assert np.all(np.diff(hist) <= 1e-12)


def test_soft_threshold():
    z = np.array([0.5 + 0j, 0.05 + 0j, -1.0 + 0j, 3j])
    out = soft_threshold(z, 0.1)
    np.testing.assert_allclose(out, [0.4, 0.0, -0.9, 2.9j])


def test_dictionary_columns_are_unit_norm():
    d = build_dictionary([0.3, 0.6], [-50.0, 50.0], [20, 60], 0.1)
    assert d.shape == (N, 8)
    np.testing.assert_allclose(np.linalg.norm(d.astype(np.complex128), axis=0), 1.0, atol=1e-5)


def test_bp_objective_decreases_and_is_sparse(grids, target):
    lam = 0.05 * float(np.max(np.abs(grids.dictionary.conj().T @ target)))
    s_hat, coeffs, _, _, obj = bp_ista(target, grids.dictionary, lam, max_iter=100)
    assert np.all(np.diff(obj) <= 1e-9)
    assert np.sum(np.abs(coeffs) > 1e-8) < grids.dictionary.shape[1]
    assert s_hat.dtype == np.complex128


def test_vmd_shapes_and_finite(target):
    rec, modes = vmd(target, 2, alpha=500.0, tau=0.0)
    assert rec.shape == (N,) and modes.shape == (2, N)
    assert np.all(np.isfinite(modes))


def test_vmd_separates_two_tones():
    t = np.arange(N) / 512.0
    x = hilbert(np.cos(2 * np.pi * 30 * t) + np.cos(2 * np.pi * 120 * t))
    rec, modes = vmd(x, 2, alpha=500.0, tau=0.0)
    assert nmse_db(x, rec) < -60.0
    assert sorted(int(np.argmax(np.abs(np.fft.fft(m)))) for m in modes) == [30, 120]


def test_vmd_stable_on_pure_noise():
    x = hilbert(np.random.default_rng(1).standard_normal(N))
    rec, modes = vmd(x, 3, alpha=500.0, tau=0.0)
    assert np.all(np.isfinite(rec)) and np.all(np.isfinite(modes))
