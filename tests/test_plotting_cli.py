import json
import os

import numpy as np
import pytest

from rcp.experiments import bat as bat_cli
from rcp.experiments import stress as stress_cli
from rcp.experiments.stress import EXAMPLE_K, example_trial, make_figures
from rcp.plotting import stress as fig
from rcp.plotting.bat import plot_diagnostic, plot_heatmaps
from rcp.plotting.tf import stft_magnitude
from rcp.preprocessing import analytic_unit


def _nonempty(path):
    return os.path.exists(path) and os.path.getsize(path) > 2000


def test_stft_magnitude_shapes():
    t, f, z = stft_magnitude(np.exp(2j * np.pi * 50 * np.arange(512) / 512), 512.0, fmax=200.0)
    assert z.shape == (len(f), len(t)) and f.max() <= 200.0 and f.min() >= 0
    assert f[np.argmax(z.mean(axis=1))] == pytest.approx(50.0, abs=2.0)


def test_stress_figures(stress_results, tmp_path, grids):
    figs = [
        (fig.plot_advantage_heatmap, (stress_results, str(tmp_path / "h.png"))),
        (fig.plot_nmse_vs_k, (stress_results, str(tmp_path / "k.png"), 10)),
        (fig.plot_atoms_runtime, (stress_results, str(tmp_path / "a.png"), 10)),
    ]
    for fn, args in figs:
        fn(*args)
        assert _nonempty(args[1])


def test_example_figures(tmp_path, grids):
    examples = [example_trial(f, 10, k=2, sigma=0.1, grids=grids) for f in sorted(EXAMPLE_K)]
    fig.plot_waveforms(examples, str(tmp_path / "w.png"))
    fig.plot_timefreq(examples, str(tmp_path / "t.png"))
    assert _nonempty(str(tmp_path / "w.png")) and _nonempty(str(tmp_path / "t.png"))


def test_make_figures_lists_written_files(stress_results, tmp_path):
    written = make_figures(stress_results, str(tmp_path))
    assert len(written) == 3 and all(_nonempty(p) for p in written)


def test_bat_figures(tmp_path, rng):
    from rcp.data.bat import FS_SIM, simulate_bat_call

    call = simulate_bat_call(10.0, rng)
    plot_diagnostic(call.noisy, FS_SIM, 25e3, 70e3, 4, str(tmp_path / "d.png"))
    s, _ = analytic_unit(call.noisy)
    rec = {m: s for m in ("RCP", "OMP", "MP", "BP (IST)", "VMD")}
    plot_heatmaps(s, s, rec, FS_SIM, (25e3, 70e3), "title", str(tmp_path / "hm.png"))
    assert _nonempty(str(tmp_path / "d.png")) and _nonempty(str(tmp_path / "hm.png"))


def test_bat_cli_simulated(tmp_path, coarse_build, capsys):
    bat_cli.main(["--sim", "--trials", "1", "--k", "1", "2", "3", "--kfig", "2", "--outdir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "SIMULATED bat call" in out and "NMSE (dB)" in out
    for name in ("bat_results.txt", "bat_results.json", "bat_diagnostic.png", "Fig_Bat_Heatmap.png"):
        assert (tmp_path / name).exists()
    assert "NMSE (dB)" in (tmp_path / "bat_results.txt").read_text()
    assert json.loads((tmp_path / "bat_results.json").read_text())["config"]["sim"] is True


def test_bat_cli_ignores_notebook_kernel_args(tmp_path, coarse_build, capsys):
    bat_cli.main(
        ["--sim", "--trials", "1", "--k", "1", "--nofigs", "--outdir", str(tmp_path), "-f", "kernel.json"]
    )
    assert "ignoring unknown arguments" not in capsys.readouterr().err


def test_bat_cli_warns_on_unknown_argument(tmp_path, coarse_build, capsys):
    bat_cli.main(
        ["--sim", "--trials", "1", "--k", "1", "--nofigs", "--outdir", str(tmp_path), "--bogus", "1"]
    )
    assert "ignoring unknown arguments" in capsys.readouterr().err


def test_stress_cli_from_json(stress_results, tmp_path, coarse_build, capsys):
    src = tmp_path / "res.json"
    stress_results.save(str(src))
    outdir = tmp_path / "out"
    stress_cli.main(["--from-json", str(src), "--outdir", str(outdir), "--no-examples"])
    assert "saved:" in capsys.readouterr().out
    assert (outdir / "stress_report.txt").exists() and (outdir / "Fig_Stress_Heatmap.png").exists()


def test_stress_cli_quick_run(tmp_path, coarse_build, capsys):
    stress_cli.main(
        [
            "--trials",
            "1",
            "--k",
            "2",
            "--snr",
            "10",
            "--families",
            "0",
            "3",
            "--procs",
            "1",
            "--no-examples",
            "--outdir",
            str(tmp_path),
            "-f",
            "kernel.json",
        ]
    )
    assert (tmp_path / "stress_results.json").exists()
    assert "stress test:" in capsys.readouterr().out


def test_stress_parser_defaults():
    args = stress_cli.build_parser().parse_args([])
    assert args.trials == 6 and args.sigma == 0.1 and args.procs == 2
    assert args.k == [1, 2, 3, 4, 5, 6, 8, 10, 12]
