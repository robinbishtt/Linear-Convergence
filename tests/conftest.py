import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from rcp.atoms import build_atoms  # noqa: E402
from rcp.constants import SIGMA, N  # noqa: E402
from rcp.search import Grids, GridSpec  # noqa: E402

COARSE = GridSpec(
    n_t_rcp=14, n_f_rcp=40, n_t_omp=24, n_c=7, c_max=200.0, dict_n_t=4, dict_n_c=3, dict_df_bins=24
)


@pytest.fixture(scope="session")
def coarse_spec() -> GridSpec:
    return COARSE


@pytest.fixture(scope="session")
def grids() -> Grids:
    return Grids.build(0.1, COARSE)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture(scope="session")
def two_chirps() -> tuple[np.ndarray, np.ndarray]:
    theta = np.array([[0.3, 40.0, 120.0], [0.7, 120.0, -90.0]])
    alpha = np.array([1.0, 0.8 * np.exp(0.7j)])
    s = build_atoms(theta, 0.1) @ alpha
    return s / np.linalg.norm(s), theta


@pytest.fixture(scope="session")
def sigma() -> float:
    return SIGMA


@pytest.fixture(scope="session")
def n() -> int:
    return N


@pytest.fixture
def coarse_build(monkeypatch, coarse_spec):
    original = Grids.build.__func__

    def build(cls, sigma=SIGMA, spec=None):
        return original(cls, sigma, spec or coarse_spec)

    monkeypatch.setattr(Grids, "build", classmethod(build))


@pytest.fixture(scope="session")
def stress_results(coarse_spec):
    from rcp.experiments.stress import StressConfig, run_stress

    original = Grids.build.__func__

    def build(cls, sigma=SIGMA, spec=None):
        return original(cls, sigma, spec or coarse_spec)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Grids, "build", classmethod(build))
        return run_stress(StressConfig(trials=2, k=(2, 4), snr=(10,), procs=1), log=lambda m: None)
