# Riemannian Chirplet Pursuit (RCP)

Sparse decomposition of a signal into a few Gaussian chirplets. The nonlinear atom parameters (centre, frequency, chirp rate) are refined jointly on the unit sphere after a grid-search initialisation, with the amplitudes profiled out by a Gram-corrected Huber projector.

The repository contains the method, four baselines (OMP, MP, BP by IST, VMD) and two experiments:

1. a **synthetic stress test** over seven signal families, five SNRs and nine model orders;
2. a **bat echolocation benchmark** on a real recording, with a simulated call for checking the pipeline.

## Install

```bash
git clone https://github.com/robinbishtt/Linear-Convergence.git
cd Linear-Convergence
pip install -e ".[dev]"
```

Python 3.10 or newer. Runtime dependencies: numpy, scipy, matplotlib.

## Usage

```python
import numpy as np
from rcp import rcp, GridSpec, Grids

grids = Grids.build(sigma=0.1)
out = rcp(s, 4, grids.t_rcp, grids.c, grids.f_rcp, sigma=0.1)
out.reconstruction, out.theta, out.alpha
```

`s` is a unit-energy analytic signal with 512 samples. Recordings with another length or rate are resampled to this domain by `rcp.data.bat.prepare_real`.

### Stress test

```bash
rcp-stress --outdir results            # full run, 210 realizations (315 cells), about 2 h on 2 cores
rcp-stress --quick --outdir out        # 2 trials, K in {2, 4, 8}, SNR in {0, 10, 30}
rcp-stress --from-json results/stress_results.json --outdir results
```

### Bat benchmark

```bash
rcp-bat --sim --outdir bat_sim                    # simulated call
rcp-bat --outdir bat_out                          # downloads the recording
rcp-bat --file bat_echo.mat --band 25 70          # own file, passband override in kHz
```

The recording is downloaded from SPIB (https://spib.linse.ufsc.br/data/bio/bat_echo.mat); without network access pass `--file` instead. Data: *Eptesicus fuscus* echolocation call, courtesy of Curtis Condon, Ken White and Al Feng, Beckman Institute, University of Illinois.

Three comparisons are reported, all as NMSE in dB:

| Method | Input | Reference |
|---|---|---|
| A | raw call | raw call |
| B | raw call | bandpass-filtered call (Butterworth, order 4, zero phase) |
| C | filtered call | filtered call |

On the simulated call the noise-free fundamental is also available (columns `T` and `TC`). The passband is estimated from the strongest spectrogram ridge; check `bat_diagnostic.png` and override with `--band` if it does not enclose the fundamental.

In Google Colab, `!pip install -e .` from the cloned folder and then `!rcp-bat` or `!rcp-stress` work as they are; output files are offered for download at the end of the run.

## Real-call sparse higher-K result

On the same SPIB recording, OMP-initialized RCP with `sigma = 0.075`, 150 refinement iterations and `K = 12, 16, 24, 32` is best in **6 of 12 A/B/C/K cells** against OMP, MP, BP (IST) and VMD, with mean gain **+0.431 dB** over the best baseline and worst cell **-3.761 dB**. Method C improves at every tested K and Method A at K=24 and K=32; Method B remains behind BP (IST) at every tested K. This is a single-sample tuning result, not a uniformly SOTA-best or ground-truth denoising claim.

See [real_bat/README.md](real_bat/README.md) for the full table, limitations and reproduction command:

```bash
python real_bat/run.py --file bat_echo.mat --outdir real_bat/results
```

## Results of the stress test

Settings: atom width 0.1 s, 6 trials per family/SNR combination, error measured against the noise-free signal. One prefiltered SNR 0 trial fails band estimation, leaving 209 analyzed records. Full tables are in `results/stress_report.txt`, raw records in `results/stress_results.json`.

| Family | Outcome |
|---|---|
| linear chirp | RCP best at K = 3 to 6 for SNR of 10 dB and above (+8.4 to +8.9 dB over the best other method at K = 3); the best competitor is ahead at K of 8 or more for SNR of 10 dB and below |
| crossing chirps | RCP ahead at K of 5 or more from SNR 5 dB, up to +9.2 dB at K = 8 and 30 dB |
| bat sweep + harmonics | RCP ahead for K of 2 or more from SNR 5 dB, up to +6.6 dB at K = 8 |
| stationary tones | VMD leads at K = 4 and 5 for every SNR and at K = 3 and 6 from SNR 10 dB, by up to 18 dB; RCP is better at K of 10 or 12 from SNR 5 dB |
| sinusoidal FM | all methods are poor; the best competitor is ahead by up to 5.5 dB |
| short bursts | all methods are poor; the best competitor is ahead by up to 3.2 dB |
| bat fundamental, prefiltered | RCP ahead by 3.0 to 3.8 dB at K = 2 for every SNR, and by up to 10.2 dB at K = 3 from SNR 5 dB; OMP is ahead at SNR 0 dB and K = 3 |

BP (IST) returns 82 to 1184 non-zero atoms per family/SNR mean (individual runs: 80 to 1324), while RCP uses K = 1 to 12. In the recorded run, mean RCP time was 0.32 s at K = 4 and 0.91 s at K = 12, against 0.02 to 0.15 s for the greedy methods and VMD (single machine, timings depend on the hardware).

Figures are in `results/`: `Fig_Stress_Heatmap.png`, `Fig_Stress_NMSE_vs_K.png`, `Fig_Stress_Atoms_Runtime.png`, `Fig_Stress_Waveforms.png`, `Fig_Stress_TimeFreq.png`.

## Layout

```
src/rcp/
  atoms.py  losses.py  projection.py  search.py  pursuit.py
  baselines/    omp, mp, vmd, bp
  data/         bat recording and simulation, synthetic families
  experiments/  bat.py, stress.py, methods.py
  plotting/     figures
tests/          pytest suite
results/        stress-test records, report and figures
```

## Development

```bash
make lint     # ruff
make type     # mypy
make test     # pytest, about 1 min
```

## License

MIT, see `LICENSE`.
