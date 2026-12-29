# 🔥🧠 Physics-Informed Neural Operator (PINO) for Forest-Fire Spatial Mapping — India (2000–2022)

A convection-diffusion-reaction (CDR) equation inside a Fourier neural operator, trained on monthly MODIS fire detections
over India (2000-11 to 2022-12, 256 x 256 grid, about 12 km). Input: the 15 variables as 16 channels.

## Current results (16 channels, 3 seeds)

ROC-AUC on test cells, mean over seeds and folds. Source: `CDR_PINN_Data/unified/analysis/SUMMARY_cdr_unified.csv`.

| Track | No physics | Diffusion | Diffusion + advection | Full CDR |
|---|---:|---:|---:|---:|
| A: random cells | 0.937 | 0.792 | 0.801 | 0.797 |
| B1: 2-degree spatial blocks (3 folds) | 0.650 | 0.575 | 0.639 | 0.630 |
| B2: held-out regions (6) | 0.540 | not run | not run | 0.531 |
| B3: held-out years | 0.963 | 0.814 | 0.833 | 0.876 |

No configuration with physics beats the same network without it on these mean scores. Earlier 7-covariate results and the
August 2026 PINN are superseded and remain in the git history.

`cdr_pinn/run_unified_protocol.py` contains corrections made on 2026-10-24 and writes to `CDR_PINN_Data/unified_corrected/`.
Those reruns are not published here yet. The table above comes from the runner as it was before the corrections.

## Layout

| Path | Content |
|---|---|
| `cdr_pinn/build_monthly_stacks.py`, `add_missing_static_fields.py` | build the monthly input data |
| `cdr_pinn/model.py`, `spectral_ops.py`, `losses.py`, `preprocessing.py` | operator, equation terms, losses, inputs |
| `cdr_pinn/run_unified_protocol.py`, `run_forward_track.py` | training and evaluation |
| `cdr_pinn/analyze_unified.py`, `term_magnitudes.py`, `own_equation_residuals.py`, `compare_three_models.py`, `generate_figures.py` | tables, diagnostics, figures |
| `cdr_pinn/test_*.py` | checks of the operator and the losses |
| `CDR_PINN_Data/unified/` | predictions, partitions and tables of the current runs |

## Run

```bash
pip install -r requirements.txt
cd cdr_pinn
python build_monthly_stacks.py && python add_missing_static_fields.py
python run_unified_protocol.py --tracks A,B1,B2,B3 --configs nophys,full --seeds 42,43,44
python analyze_unified.py
```

Training needs PyTorch with CUDA. Checkpoints and the monthly input data are not tracked.

## Citation

- Biswas, U., Mahato, S., & Joshi, P. K. (2025). *Environmental Science and Pollution Research*, 32, 4856–4878.
- Dahal, A., & Lombardo, L. (2024). Physics-informed neural networks for spatial
  hazard prediction. *JGR: Machine Learning and Computation*. arXiv:2407.06785 —
  architecture precedent for a static-tabular hazard-susceptibility PINN.
- Rodrigues, M., Resco de Dios, V., Sil, Â., Cunill Camprubí, À., & Fernandes, P. M.
  (2024). *Agricultural and Forest Meteorology*, 346 — the VPD/dead-fuel-moisture
  relationship underlying the dryness-proxy physics constraint.

## License

No license has been chosen yet for this repository's code.
