import json
import os

import numpy as np
import pytest

from rcp.data.bat import FS_SIM, simulate_bat_call
from rcp.experiments.bat import BatConfig, fmt, format_tables, run_bat, run_trial
from rcp.experiments.methods import METHODS, run_methods
from rcp.experiments.stress import (
    StressResults,
    example_trial,
    prepare_unit,
    run_unit,
    stress_report,
)
from rcp.io import Tee, configure_logging, run_metadata
from rcp.metrics import nmse_db

HERE = os.path.dirname(__file__)


def test_run_methods_returns_all_methods(grids, two_chirps):
    s, _ = two_chirps
    out = run_methods(s, 2, grids, 0.1)
    assert tuple(out) == METHODS
    assert all(v.shape == s.shape for v in out.values())


def test_fmt():
    assert fmt([1.0]) == "1.00"
    assert fmt([1.0, 3.0]) == "2.00 +/- 1.00"
    assert fmt([1.0, float("-inf")]) == "-inf"


def test_run_trial_with_truth(grids):
    call = simulate_bat_call(20.0, np.random.default_rng(7))
    res, band, acc = run_trial(call.noisy, call.fundamental, FS_SIM, 2, grids, None, (2, 4), 0.1)
    assert {"RCP", "OMP", "MP", "BP (IST)", "VMD", "Raw copy", "True fundamental"} <= set(res)
    assert {"A", "C", "T", "TC", 2, 4} <= set(res["RCP"])
    assert res["Raw copy"]["A"] == float("-inf")
    assert band[0] < band[1] and acc is not None and acc < 0.0


def test_run_trial_without_truth(grids):
    call = simulate_bat_call(20.0, np.random.default_rng(7))
    res, _, acc = run_trial(call.noisy, None, FS_SIM, 2, grids, None, (4,), 0.1)
    assert "T" not in res["RCP"] and acc is None


def test_format_tables_contains_every_method(grids):
    call = simulate_bat_call(20.0, np.random.default_rng(7))
    res, *_ = run_trial(call.noisy, call.fundamental, FS_SIM, 2, grids, None, (2, 4, 6), 0.1)
    text = format_tables([res], (2, 4, 6), has_truth=True)
    for name in ("RCP", "OMP", "MP", "BP (IST)", "VMD", "Raw copy", "order 6"):
        assert name in text


def test_run_bat_simulated_writes_outputs(tmp_path, coarse_build):
    cfg = BatConfig(sim=True, trials=1, k=[1, 2, 3], kfig=2, outdir=str(tmp_path))
    files = run_bat(cfg)
    for f in files:
        if not f.endswith(".txt"):
            assert os.path.getsize(f) > 0
    names = {os.path.basename(f) for f in files}
    assert {"bat_diagnostic.png", "bat_results.json", "Fig_Bat_Heatmap.png"} <= names
    assert any(n.startswith("Fig_Bat_NMSE") for n in names)
    data = json.loads((tmp_path / "bat_results.json").read_text())
    assert len(data["runs"]) == 3 and "RCP" in data["runs"][0]["nmse_db"]


def test_run_bat_real_recording_path(tmp_path, coarse_build):
    from scipy.io import savemat

    call = simulate_bat_call(30.0, np.random.default_rng(1))
    path = tmp_path / "rec.mat"
    savemat(path, {"echo": call.noisy})
    cfg = BatConfig(file=str(path), fs=FS_SIM, k=[1, 2], figs=False, outdir=str(tmp_path / "out"))
    files = run_bat(cfg)
    assert any(f.endswith("bat_results.json") for f in files)


def test_prepare_unit_shapes():
    p = prepare_unit(0, 10, 0)
    assert p is not None and p.s.shape == (512,) and p.band is None
    assert np.linalg.norm(p.s) == pytest.approx(1.0)
    q = prepare_unit(6, 10, 0)
    assert q is not None and q.band is not None
    assert np.linalg.norm(q.s) == pytest.approx(1.0)


def test_run_unit_record_structure(coarse_build):
    key, rec = run_unit((0, 30, 0, 0.1, (1, 2)))
    assert key == "0|30|0|0.1"
    assert set(rec["nmse"]) == {"1", "2"}
    assert set(rec["nmse"]["2"]) == {"RCP", "OMP", "MP", "VMD"}
    assert rec["time"]["BP (IST)"] > 0 and len(rec["bp"]) == 2


@pytest.mark.slow
def test_golden_unit_matches_stored_result():
    with open(os.path.join(HERE, "data", "golden_unit.json")) as fh:
        g = json.load(fh)
    fam, snr, trial, sigma = g["key"].split("|")
    _, rec = run_unit((int(fam), int(snr), int(trial), float(sigma), tuple(g["ks"])))
    for k in g["ks"]:
        for m, v in g["nmse"][str(k)].items():
            assert rec["nmse"][str(k)][m] == pytest.approx(v, abs=1e-6)
    assert rec["bp"][0] == pytest.approx(g["bp"][0], abs=1e-6)
    assert rec["bp"][1] == g["bp"][1]
    assert rec["noisy"] == pytest.approx(g["noisy"], abs=1e-9)


def test_stress_results_accessors(stress_results):
    r = stress_results
    assert r.families == list(range(7)) and r.snrs == [10] and r.ks == [2, 4]
    assert r.errors(0, 10, 2).shape == (2, 4)
    adv, win = r.advantage(0, 10, 4)
    assert np.isfinite(adv) and 0.0 <= win <= 1.0
    bp, nz = r.bp(0, 10)
    assert nz > 0 and np.isfinite(bp)
    assert r.noisy(0, 10) > -15.0
    assert r.mean_time("RCP", 4) > 0 and r.mean_time("BP (IST)") > 0


def test_stress_results_roundtrip(stress_results, tmp_path):
    path = str(tmp_path / "r.json")
    stress_results.save(path)
    again = StressResults.load(path)
    assert again.units.keys() == stress_results.units.keys()
    assert again.meta["config"]["trials"] == 2
    assert again.advantage(0, 10, 2) == stress_results.advantage(0, 10, 2)


def test_stress_report_text(stress_results):
    text = stress_report(stress_results)
    assert "linear chirp" in text and "RCP" in text and "BP" in text


def test_stress_results_count_band_failures():
    res = StressResults({"6|0|0|0.1": {"bandfail": True}})
    assert res.failed == {(6, 0): 1} and res.families == []


def test_example_trial(grids):
    ex = example_trial(0, 10, k=2, sigma=0.1, grids=grids)
    assert set(ex.recon) == {"RCP", "OMP", "MP", "VMD"}
    assert ex.other in {"OMP", "MP", "VMD"} and not ex.is_bat
    assert ex.nmse["RCP"] == pytest.approx(nmse_db(ex.truth, ex.recon["RCP"]))


def test_example_trial_bat_family(grids):
    ex = example_trial(2, 10, k=2, sigma=0.1, grids=grids)
    assert ex.is_bat


def test_tee_mirrors_stdout(tmp_path, capsys):
    path = tmp_path / "log.txt"
    tee = Tee(str(path))
    tee.write("hello\n")
    tee.progress("only console")
    tee.close()
    out = capsys.readouterr().out
    assert "hello" in out and "only console" in out
    assert path.read_text() == "hello\n"


def test_run_metadata_keys():
    assert {"python", "numpy", "scipy", "platform"} <= set(run_metadata())


def test_configure_logging_is_idempotent(capsys):
    import logging

    configure_logging()
    configure_logging()
    assert len(logging.getLogger("rcp").handlers) == 1
    logging.getLogger("rcp.test").info("message")
    assert "message" in capsys.readouterr().out
