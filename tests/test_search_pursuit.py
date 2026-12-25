import numpy as np
import pytest

from rcp.atoms import chirplet_atom
from rcp.constants import N, T
from rcp.metrics import nmse_db
from rcp.pursuit import chirp_rate_curvature, rcp
from rcp.search import Grids, GridSpec, f_bins_from_range, grid_search_atom


def test_f_bins_unique_and_in_range():
    b = f_bins_from_range(4.0, 252.0, 100)
    assert len(b) == len(np.unique(b))
    assert b.min() == 4 and b.max() == 252


def test_grid_search_finds_planted_chirplet(grids):
    r = chirplet_atom(0.5, 80.0, 100.0, 0.1)
    t0, f0, c, score = grid_search_atom(r, grids.t_rcp, grids.c, grids.f_rcp, 0.1)
    assert abs(t0 - 0.5) < 0.05 and abs(f0 - 80.0) < 6.0 and abs(c - 100.0) < 70.0
    assert score > 0.8


def test_zoom_never_decreases_score(grids):
    r = chirplet_atom(0.37, 63.0, -40.0, 0.1)
    coarse = grid_search_atom(r, grids.t_rcp, grids.c, grids.f_rcp, 0.1, zoom=False)[3]
    fine = grid_search_atom(r, grids.t_rcp, grids.c, grids.f_rcp, 0.1, zoom=True)[3]
    assert fine >= coarse


@pytest.mark.parametrize("mode", ["gn", "rgd"])
def test_rcp_recovers_two_chirps(grids, two_chirps, mode):
    s, theta = two_chirps
    out = rcp(s, 2, grids.t_rcp, grids.c, grids.f_rcp, sigma=0.1, max_iter=150, mode=mode)
    assert nmse_db(s, out.reconstruction) < -25.0
    order = np.argsort(out.theta[:, 0])
    np.testing.assert_allclose(out.theta[order, 0], theta[:, 0], atol=0.02)
    np.testing.assert_allclose(out.theta[order, 1], theta[:, 1], atol=3.0)


def test_rcp_objective_is_monotone(grids, two_chirps):
    s, _ = two_chirps
    out = rcp(s, 2, grids.t_rcp, grids.c, grids.f_rcp, sigma=0.1, record=True)
    assert np.all(np.diff(out.objective) <= 1e-9)


def test_refinement_recovers_off_grid_atom():
    t_grid = np.linspace(0.03 * T, 0.97 * T, 50)
    c_grid = np.linspace(-200.0, 200.0, 20)
    f_bins = f_bins_from_range(4.0, 252.0, 100)
    s = chirplet_atom(0.43, 71.3, 37.0, 0.1)
    start = grid_search_atom(s, t_grid, c_grid, f_bins, 0.1)[3]
    out = rcp(s, 1, t_grid, c_grid, f_bins, sigma=0.1)
    assert start < 1.0
    assert nmse_db(s, out.reconstruction) < -45.0
    assert np.all(np.abs(out.theta[0] - [0.43, 71.3, 37.0]) < [1e-3, 0.1, 0.5])


def test_rcp_output_shapes(grids, two_chirps):
    s, _ = two_chirps
    out = rcp(s, 3, grids.t_rcp, grids.c, grids.f_rcp, sigma=0.1)
    assert out.reconstruction.shape == (N,)
    assert out.theta.shape == (3, 3) and out.alpha.shape == (3,)


def test_rcp_rejects_bad_input(grids):
    with pytest.raises(ValueError):
        rcp(np.zeros(N - 1, complex), 1, grids.t_rcp, grids.c, grids.f_rcp)
    with pytest.raises(ValueError):
        rcp(np.zeros(N, complex), 0, grids.t_rcp, grids.c, grids.f_rcp)


def test_rcp_is_deterministic(grids, two_chirps):
    s, _ = two_chirps
    a = rcp(s, 2, grids.t_rcp, grids.c, grids.f_rcp, sigma=0.1)
    b = rcp(s, 2, grids.t_rcp, grids.c, grids.f_rcp, sigma=0.1)
    np.testing.assert_array_equal(a.reconstruction, b.reconstruction)


def test_chirp_rate_curvature_positive(two_chirps):
    s, theta = two_chirps
    h = chirp_rate_curvature(s, theta, 0.1)
    assert h.shape == (2,) and np.all(h > 0)


def test_grids_shapes(coarse_spec):
    g = Grids.build(0.1, coarse_spec)
    assert len(g.t_rcp) == coarse_spec.n_t_rcp
    assert len(g.c) == coarse_spec.n_c
    assert g.dictionary.shape[0] == N
    assert g.dictionary.dtype == np.complex64


def test_gridspec_is_frozen():
    with pytest.raises(AttributeError):
        GridSpec().n_c = 3


def test_rcp_accepts_omp_theta_init(grids, two_chirps):
    s, _ = two_chirps
    from rcp.baselines import omp

    theta = omp(s, 2, grids.t_omp, grids.c, grids.f_omp, 0.1)[1]
    out = rcp(
        s,
        2,
        grids.t_rcp,
        grids.c,
        grids.f_rcp,
        sigma=0.1,
        max_iter=150,
        theta_init=theta,
    )
    assert out.theta.shape == (2, 3)
    assert np.all(np.isfinite(out.reconstruction))
    assert nmse_db(s, out.reconstruction) < 0.0


def test_rcp_rejects_wrong_theta_init_shape(grids, two_chirps):
    s, _ = two_chirps
    with pytest.raises(ValueError, match="theta_init"):
        rcp(
            s,
            2,
            grids.t_rcp,
            grids.c,
            grids.f_rcp,
            sigma=0.1,
            theta_init=np.zeros((1, 3)),
        )
