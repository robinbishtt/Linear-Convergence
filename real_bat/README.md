# Real-call sparse RCP result

This folder contains the completed real-call improvement experiments on the SPIB `bat_echo.mat` recording (SHA-256 `a2d18dc682b3cfc479c37f5609b3652be79b9ef5f536406aa4d54b9affea0672`).

## Best completed configuration

`best_config.json` selects OMP initialization followed by the existing joint RCP refinement and replacement, with atom width `sigma = 0.075`, 150 refinement iterations and `K = 12, 16, 24, 32`.

The comparison uses the same prepared real call and the repository's A/B/C NMSE definitions. The best baseline at each cell is the minimum NMSE among OMP, MP, BP (IST) and VMD. Positive gain means lower NMSE than that best baseline.

| K | RCP A | RCP B | RCP C | Best baseline A | Best baseline B | Best baseline C | Gain A | Gain B | Gain C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | -15.375 | -10.500 | -25.397 | -19.136 | -11.453 | -22.295 | -3.761 | -0.954 | +3.102 |
| 16 | -17.409 | -10.194 | -28.004 | -19.136 | -11.453 | -23.082 | -1.727 | -1.259 | +4.922 |
| 24 | -20.061 | -9.935 | -31.716 | -19.136 | -11.453 | -28.487 | +0.925 | -1.518 | +3.228 |
| 32 | -22.463 | -9.906 | -34.211 | -21.081 | -11.453 | -31.831 | +1.381 | -1.547 | +2.380 |

RCP is best in **6 of 12 A/B/C/K cells**, with mean SOTA gain **+0.4309 dB** and worst cell **-3.7614 dB**. Method C improves at every tested K and Method A improves at K=24 and K=32. Method B remains behind BP (IST) at every tested K.

This is a **single-sample, sample-specific tuning result**, not a uniformly SOTA-best model and not a ground-truth denoising claim. The real recording has no noise-free target. The earlier width sweep also remains available: `sigma=0.1` improved base RCP by +2.1457 dB, but was not uniformly best against the other methods.

## Reproduce

From the repository root:

```bash
python real_bat/run.py --file bat_echo.mat --outdir real_bat/reproduced
```

If `bat_echo.mat` is absent, the script downloads the SPIB recording. The script writes `best_reproduction.json` with input hash, environment, every baseline measurement and per-cell gains.

## Files

- `best_config.json`: winning completed configuration.
- `run.py`: standalone reproduction of the OMP-initialized result.
- `results/higher_k.json`: raw higher-K records, including all baseline measurements.
- `results/base_12_variants.csv`: complete base-plus-12-variant sweep.
- `results/bat_diagnostic.png`: estimated-band diagnostic for the real recording.
