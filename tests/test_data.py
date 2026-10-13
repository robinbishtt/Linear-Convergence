import numpy as np
import pytest
from scipy.io import savemat, wavfile

from rcp.constants import N
from rcp.data.bat import (
    DATA_FS,
    FS_SIM,
    fetch_data,
    load_signal,
    prepare_real,
    segment_call,
    simulate_bat_call,
)
from rcp.data.synthetic import FAMILIES, add_noise, make_clean, unit_rng


def test_simulated_call_shapes(rng):
    call = simulate_bat_call(10.0, rng)
    assert call.noisy.shape == call.fundamental.shape == call.clean.shape == (N,)


def test_simulated_call_snr(rng):
    call = simulate_bat_call(10.0, rng)
    noise = call.noisy - call.clean
    snr = 10 * np.log10(np.mean(call.clean**2) / np.mean(noise**2))
    assert snr == pytest.approx(10.0, abs=1.0)


def test_simulated_call_reproducible():
    a = simulate_bat_call(10.0, np.random.default_rng(3))
    b = simulate_bat_call(10.0, np.random.default_rng(3))
    np.testing.assert_array_equal(a.noisy, b.noisy)


def test_fundamental_is_part_of_clean(rng):
    call = simulate_bat_call(30.0, rng)
    assert np.linalg.norm(call.fundamental) < np.linalg.norm(call.clean)


def test_load_mat_picks_largest_numeric_variable(tmp_path):
    x = np.random.default_rng(0).standard_normal(1000) + 5.0
    path = tmp_path / "rec.mat"
    savemat(path, {"short": np.arange(10.0), "echo": x, "label": "bat"})
    fs, y = load_signal(str(path), fs_default=DATA_FS)
    assert fs == DATA_FS and len(y) == 1000
    assert abs(y.mean()) < 1e-12


def test_load_mat_named_variable(tmp_path):
    path = tmp_path / "rec.mat"
    savemat(path, {"a": np.arange(20.0), "b": np.arange(50.0)})
    _, y = load_signal(str(path), 1.0, var="a")
    assert len(y) == 20


def test_load_mat_without_numeric_data_raises(tmp_path):
    path = tmp_path / "empty.mat"
    savemat(path, {"label": "text"})
    with pytest.raises(ValueError):
        load_signal(str(path), 1.0)


def test_load_wav_and_text(tmp_path):
    x = (np.sin(np.arange(400) / 5) * 1000).astype(np.int16)
    wav = tmp_path / "a.wav"
    wavfile.write(wav, 44100, x)
    fs, y = load_signal(str(wav), 1.0)
    assert fs == 44100 and len(y) == 400
    txt = tmp_path / "a.txt"
    np.savetxt(txt, x[:100])
    fs, y = load_signal(str(txt), 123.0)
    assert fs == 123.0 and len(y) == 100


def test_fetch_data_skips_existing_file(tmp_path):
    path = tmp_path / "bat.mat"
    path.write_bytes(b"x")
    assert fetch_data(url="http://invalid.invalid/none", path=str(path)) == str(path)


def test_segment_call_isolates_burst():
    fs = 143e3
    n = 20000
    t = np.arange(n) / fs
    x = 1e-3 * np.random.default_rng(0).standard_normal(n)
    i0, i1 = 9000, 10200
    tt = t[i0:i1] - t[i0]
    x[i0:i1] += np.hanning(i1 - i0) * np.cos(2 * np.pi * (60e3 * tt - 0.5 * 2e7 * tt**2))
    seg, fs_eq = segment_call(x, fs)
    assert len(seg) == N
    assert fs * N / 1500 < fs_eq < fs * N / 600
    assert np.linalg.norm(seg[N // 4 : 3 * N // 4]) > 0.5 * np.linalg.norm(seg)


def test_prepare_real_short_input_is_resampled_only():
    x = np.random.default_rng(0).standard_normal(300)
    y, fs_eq = prepare_real(x, 1000.0)
    assert len(y) == N and fs_eq == pytest.approx(1000.0 * N / 300)


@pytest.mark.parametrize("family", range(len(FAMILIES)))
def test_family_clean_signals(family):
    clean, fund = make_clean(family, unit_rng(family, 10, 0))
    assert clean.shape == (N,) and np.all(np.isfinite(clean)) and np.linalg.norm(clean) > 0
    assert (fund is not None) == (family == 6)


def test_make_clean_unknown_family():
    with pytest.raises(ValueError):
        make_clean(99, np.random.default_rng(0))


def test_add_noise_snr():
    clean = np.cos(np.arange(N) / 7.0)
    noisy = add_noise(clean, 10.0, np.random.default_rng(0))
    snr = 10 * np.log10(np.mean(clean**2) / np.mean((noisy - clean) ** 2))
    assert snr == pytest.approx(10.0, abs=1.0)


def test_unit_rng_is_deterministic_and_distinct():
    a = unit_rng(1, 10, 0).standard_normal(3)
    b = unit_rng(1, 10, 0).standard_normal(3)
    c = unit_rng(1, 10, 1).standard_normal(3)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_sim_rate_constant():
    assert FS_SIM == 400e3
