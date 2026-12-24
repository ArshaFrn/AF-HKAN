# AF-HKAN

Official implementation of **Adaptive Fractional Hilbert Kolmogorov–Arnold Networks for Stable Data-Driven and Derivative-Informed Learning** (`A-HKAN` and `AF-HKAN`).

## Repository Structure

```text
AF-HKAN/
├── afhkan/                 # Core architecture (layers, ops, models, losses)
│   ├── layers/
│   ├── losses/
│   ├── models/
│   └── ops/
├── configs/                # Shared configuration and paths
│   └── common.py
├── experiments/            # Unified experiment scripts
│   ├── common/             # Baselines, fMRI/training utilities, plotting style
│   ├── exp01_...py
│   └── ...
├── data/
│   └── README.md           # Instructions for OpenNeuro ds000113 (studyforrest)
├── run_all.py              # Unified CLI entry point
├── requirements.txt
└── LICENSE
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

List all available experiments:

```bash
python run_all.py --list
```

Run an experiment suite (`synthetic`, `fmri`, `analysis`, or `all`):

```bash
python run_all.py --suite synthetic
python run_all.py --suite fmri
python run_all.py --suite analysis
python run_all.py --suite all
```

Run specific experiments:

```bash
python run_all.py --exp exp06 exp09 exp18
```

## Paper Mapping

| Experiment ID | Script | Paper Section / Table / Figure |
| --- | --- | --- |
| `exp01` | `experiments/exp01_motivating_obs.py` | Section 3, Fig. 1 |
| `exp02` | `experiments/exp02_soft_order.py` | Section 7.2, Fig. 6 |
| `exp03` | `experiments/exp03_sharp_discontinuous.py` | Section 7.1, Figs. 4–5 |
| `exp04` | `experiments/exp04_order_selection.py` | Section 7.3, Fig. 7, Table 5 |
| `exp05` | `experiments/exp05_kernel_comparison.py` | Section 7.4, Fig. 8 |
| `exp06`, `exp06b` | `experiments/exp06_kan_benchmarks.py`, `exp06b_kan_symmetric_budget.py` | Section 7.5, Fig. 9, Table 6, Table C.19 |
| `exp07` | `experiments/exp07_2d_extension.py` | Section 7.6, Fig. 10 |
| `exp08` | `experiments/exp08_ablation.py` | Section 7.7, Fig. 11, Table 7 |
| `exp09` | `experiments/exp09_exact_derivatives.py` | Section 7.8, Fig. 12, Table 8 |
| `exp10`, `exp10b` | `experiments/exp10_fmri_reconstruction.py`, `exp10b_fmri_tuned_lr.py` | Section 8.1, Fig. 13, Table 9 |
| `exp11` | `experiments/exp11_latent_excursions.py` | Section 8.2, Fig. D.25, Table D.24 |
| `exp12`, `exp12b` | `experiments/exp12_scene_validation.py`, `exp12b_hrf_validation.py` | Section 8.3, Figs. 14–15, Table 10 |
| `exp13` | `experiments/exp13_conn_single_subject.py` | Section 8.4, Fig. 16 |
| `exp14` | `experiments/exp14_conn_group.py` | Section 8.5, Figs. 17–18, Table 11 |
| `exp15` | `experiments/exp15_region_maps.py` | Section 8.6, Fig. 19 |
| `exp16` | `experiments/exp16_robustness.py` | Section 8.7, Fig. D.24 |
| `exp17` | `experiments/exp17_learned_order_t3.py` | Section 9.1, Fig. 21, Table 13 |
| `exp18` | `experiments/exp18_isolate_nu.py` | Section 9.2, Fig. 22, Table 14, Table C.20 |
| `exp19` | `experiments/exp19_boundary_jumps.py` | Appendix B.1, Fig. B.23, Table B.18 |
| `exp20` | `experiments/exp20_fmri_holdout.py` | Appendix C, Table C.22 |
| `exp21`, `exp21b` | `experiments/exp21_val_wd_control.py`, `exp21b_val_wd_complete.py` | Appendix C, Table C.23 |
| `exp22` | `experiments/exp22_connectivity_signs.py` | Appendix D.1, Fig. D.26, Table D.25 |
| `exp23` | `experiments/exp23_compute_costs.py` | Appendix C, Table C.21 |
