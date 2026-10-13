import numpy as np
import pytest

from rcp.metrics import nmse_db
from rcp.preprocessing import analytic_unit, estimate_fundamental_band, zero_phase_bandpass


def test_nmse_values():
    ref = np.ones(8)
    assert nmse_db(ref, 0.9 * ref) == pytest.approx(-20.0)
    assert nmse_db(ref, np.zeros(8)) == pytest.approx(0.0)


def test_nmse_exact_copy_is_minus_inf():
    x = np.arange(5.0) + 1
    assert nmse_db(x, x.copy()) == float("-inf")


def test_nmse_complex():
    ref = np.array([1 + 1j, 2 - 1j])
    assert nmse_db(ref, ref * 0.5) == pytest.approx(-6.0206, abs=1e-3)


def test_analytic_unit_norm_and_real_part():
    x = np.cos(2 * np.pi * 10 * np.arange(512) / 512)
    s, scale = analytic_unit(x)
    assert np.linalg.norm(s) == pytest.approx(1.0)
    np.testing.assert_allclose(s.real * scale, x, atol=1e-9)


def _sweep(fs=400e3, n=512, f0=60e3, f1=30e3):
    t = np.arange(n) / fs
    k = (f1 - f0) / t[-1]
    return np.cos(2 * np.pi * (f0 * t + 0.5 * k * t**2)) * np.hanning(n)


def test_band_covers_fundamental_sweep():
    lo, hi = estimate_fundamental_band(_sweep(), 400e3)
    assert lo < 30e3 * 1.2 and hi > 55e3 * 0.9
    assert hi < 400e3 / 2


def test_bandpass_removes_out_of_band_component():
    fs, n = 400e3, 512
    t = np.arange(n) / fs
    low = np.cos(2 * np.pi * 40e3 * t)
    high = np.cos(2 * np.pi * 120e3 * t)
    y = zero_phase_bandpass(low + high, fs, 30e3, 55e3, 4)
    core = slice(100, 400)
    assert np.linalg.norm((y - low)[core]) < 0.1 * np.linalg.norm(low[core])


def test_bandpass_is_zero_phase():
    fs, n = 400e3, 512
    t = np.arange(n) / fs
    x = np.exp(-0.5 * ((t - t.mean()) / 2e-4) ** 2) * np.cos(2 * np.pi * 40e3 * t)
    y = zero_phase_bandpass(x, fs, 30e3, 55e3, 4)
    assert np.argmax(np.abs(y)) == pytest.approx(np.argmax(np.abs(x)), abs=2)
