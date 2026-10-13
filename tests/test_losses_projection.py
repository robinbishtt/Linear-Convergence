import numpy as np
import pytest

from rcp.atoms import build_atoms
from rcp.losses import huber_grad, huber_value
from rcp.projection import profile_objective, solve_amplitudes


def test_huber_values():
    d = 0.1
    assert huber_value(0.0, d) == pytest.approx(0.0)
    assert huber_value(0.05, d) == pytest.approx(0.5 * 0.05**2 / d)
    assert huber_value(1.0, d) == pytest.approx(1.0 - 0.5 * d)


def test_huber_continuous_at_delta():
    d = 0.1
    lo, hi = huber_value(d - 1e-9, d), huber_value(d + 1e-9, d)
    assert abs(lo - hi) < 1e-8


def test_huber_grad_matches_finite_difference():
    d = 0.05
    z = np.array([0.01 + 0.02j, 0.3 - 0.2j, -0.5j])
    eps = 1e-7
    for i in range(len(z)):
        for direction in (1.0, 1.0j):
            zp, zm = z.copy(), z.copy()
            zp[i] += eps * direction
            zm[i] -= eps * direction
            fd = (huber_value(zp, d)[i] - huber_value(zm, d)[i]) / (2 * eps)
            g = huber_grad(z, d)[i]
            analytic = g.real if direction == 1.0 else g.imag
            assert analytic == pytest.approx(fd, rel=1e-4, abs=1e-6)


def test_amplitudes_recover_noiseless_mixture():
    theta = np.array([[0.3, 40.0, 50.0], [0.7, 120.0, -50.0]])
    atoms = build_atoms(theta, 0.1)
    alpha = np.array([1.0 + 0.5j, -0.4j])
    est = solve_amplitudes(atoms, atoms @ alpha, rho=1e-9, lam=0.0)
    np.testing.assert_allclose(est, alpha, atol=1e-6)


def test_amplitudes_sparsity_term_shrinks():
    atoms = build_atoms(np.array([[0.3, 40.0, 0.0], [0.7, 120.0, 0.0]]), 0.1)
    s = atoms @ np.array([1.0, 0.01])
    plain = solve_amplitudes(atoms, s, lam=0.0)
    sparse = solve_amplitudes(atoms, s, lam=0.05)
    assert abs(sparse[1]) < abs(plain[1])


def test_profile_objective_consistency():
    theta = np.array([[0.3, 40.0, 50.0], [0.7, 120.0, -50.0]])
    atoms = build_atoms(theta, 0.1)
    s = atoms @ np.array([1.0, 0.7]) / 1.3
    f, a, alpha, r, f_df = profile_objective(s, theta, 0.1)
    np.testing.assert_allclose(r, s - a @ alpha)
    assert f_df == pytest.approx(0.5 * np.vdot(r, r).real)
    assert f >= f_df
