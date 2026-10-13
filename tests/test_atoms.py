import numpy as np
import pytest

from rcp.atoms import atom_and_jacobian, build_atoms, chirplet_atom
from rcp.constants import N


@pytest.mark.parametrize("sigma", [0.05, 0.1, 0.2])
def test_unit_norm(sigma):
    assert np.linalg.norm(chirplet_atom(0.5, 60.0, 80.0, sigma)) == pytest.approx(1.0)


def test_shape_and_dtype():
    a = chirplet_atom(0.5, 60.0, 0.0)
    assert a.shape == (N,) and a.dtype == np.complex128


def test_envelope_peaks_at_centre():
    a = chirplet_atom(0.25, 30.0, 0.0, 0.05)
    assert abs(np.argmax(np.abs(a)) - round(0.25 * 512)) <= 1


def test_build_atoms_columns():
    theta = np.array([[0.3, 40.0, 10.0], [0.6, 90.0, -20.0]])
    m = build_atoms(theta, 0.1)
    assert m.shape == (N, 2)
    np.testing.assert_allclose(m[:, 1], chirplet_atom(0.6, 90.0, -20.0, 0.1))


@pytest.mark.parametrize("theta", [(0.4, 50.0, 30.0), (0.7, 130.0, -150.0)])
def test_jacobian_matches_finite_differences(theta):
    sigma = 0.1
    u, jac = atom_and_jacobian(*theta, sigma)
    np.testing.assert_allclose(u, chirplet_atom(*theta, sigma))
    steps = np.array([1e-6, 1e-5, 1e-4])
    for i in range(3):
        th_p, th_m = list(theta), list(theta)
        th_p[i] += steps[i]
        th_m[i] -= steps[i]
        fd = (chirplet_atom(*th_p, sigma) - chirplet_atom(*th_m, sigma)) / (2 * steps[i])
        np.testing.assert_allclose(jac[:, i], fd, rtol=1e-5, atol=1e-6 * np.abs(fd).max())


def test_jacobian_is_tangent_to_sphere():
    u, jac = atom_and_jacobian(0.4, 50.0, 30.0, 0.1)
    np.testing.assert_allclose(np.real(u.conj() @ jac), 0.0, atol=1e-10)
