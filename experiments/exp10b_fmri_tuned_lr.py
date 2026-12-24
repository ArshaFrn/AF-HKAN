from __future__ import annotations
import csv
import math
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from configs.common import ADAM_BETAS, ADAM_EPS, FMRI_EPOCHS_RECON, FMRI_LR_REST, GRAD_CLIP, LAMBDA_ORDER, LAMBDA_REG, LAMBDA_SMOOTH, LR_OUTPUT, LR_POLY, SEEDS_FMRI
from data.fmri_common import ROIS_RECONSTRUCTION
from data.fmri_loader_single_subject import load_for_fig8
from experiments.common.fmri_utils import _eval_series, _tensors, build_ahkan_fmri, count_params

def fit_tuned_series(y: np.ndarray, seed: int, variant_kw: dict, epochs: int=FMRI_EPOCHS_RECON, lr_scales: tuple[float, ...]=(0.25, 0.5, 1.0, 2.0)) -> tuple[float, float, int, float]:
    x_t, y_t = _tensors(y)
    best_tr_loss = float('inf')
    best_mse = float('nan')
    best_corr = float('nan')
    best_scale = 1.0
    n_params = 0
    for scale in lr_scales:
        mod = build_ahkan_fmri(max_order=2, seed=seed, mean_mode='zero_spectral', **variant_kw)
        n_params = count_params(mod)
        poly, output, rest = mod.parameter_groups()
        groups = []
        if poly:
            groups.append({'params': poly, 'lr': LR_POLY * scale})
        if output:
            groups.append({'params': output, 'lr': LR_OUTPUT * scale})
        if rest:
            groups.append({'params': rest, 'lr': FMRI_LR_REST * scale})
        opt = torch.optim.Adam(groups, betas=ADAM_BETAS, eps=ADAM_EPS)
        sched = CosineAnnealingLR(opt, T_max=max(epochs, 1))
        final_loss = float('inf')
        for _ in range(epochs):
            mod.train()
            opt.zero_grad(set_to_none=True)
            pred = mod(x_t)
            mse = torch.mean((pred - y_t) ** 2)
            loss = mse + LAMBDA_REG * mod.regularization_loss(LAMBDA_ORDER, LAMBDA_SMOOTH)
            loss.backward()
            nn.utils.clip_grad_norm_(mod.parameters(), GRAD_CLIP)
            if all((p.grad is None or torch.isfinite(p.grad).all() for p in mod.parameters())):
                opt.step()
            sched.step()
            final_loss = float(loss.detach().item())
        if math.isfinite(final_loss) and final_loss < best_tr_loss:
            best_tr_loss = final_loss
            best_scale = scale
            fit = _eval_series(mod, x_t, y_t)
            best_mse = float(fit.metrics['mse'])
            best_corr = float(fit.metrics['corr'])
    return (best_mse, best_corr, n_params, best_scale)

def main() -> None:
    out_dir = ROOT / 'outputs' / 'revision'
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = [('A-HKAN-r2(match_d=25)', dict(hidden=25, grid_size=30, spectral_transform='hilbert')), ('A-HKAN-r2(match_G=61)', dict(hidden=24, grid_size=61, spectral_transform='hilbert')), ('Mod-Sym-r2', dict(hidden=24, grid_size=30, spectral_transform='mod_symmetric')), ('Mod-Post-r2', dict(hidden=24, grid_size=30, spectral_transform='mod_post')), ('AF-HKAN-r2', dict(hidden=24, grid_size=30, spectral_transform='fractional_hilbert'))]
    bundle = load_for_fig8()
    rows = []
    print('=== Step 5b: fMRI Isolation Check with Symmetric 4-LR Tuning (zero_spectral, 180 ep) ===')
    for roi in ROIS_RECONSTRUCTION:
        y = bundle[roi].bold
        for vname, vkw in variants:
            mses, corrs, scales = ([], [], [])
            n_params = 0
            for seed in SEEDS_FMRI:
                mse, corr, n_params, sc = fit_tuned_series(y, seed, vkw)
                mses.append(mse)
                corrs.append(corr)
                scales.append(sc)
            row = {'target': f'ROI_{roi}', 'model': vname, 'params': n_params, 'epochs': FMRI_EPOCHS_RECON, 'mean_mode': 'zero_spectral', 'mse_mean': float(np.mean(mses)), 'mse_std': float(np.std(mses)), 'corr_mean': float(np.mean(corrs)), 'selected_scales': ';'.join((str(s) for s in scales))}
            rows.append(row)
            print(f"  ROI {roi:2d} | {vname:23s} (P={n_params:5d}) | MSE={row['mse_mean']:.4f}±{row['mse_std']:.4f} | corr={row['corr_mean']:.4f} | scales=[{row['selected_scales']}]")
    csv_path = out_dir / 'rev04b_fmri_4lr_tuned.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'Saved to {csv_path}')
if __name__ == '__main__':
    main()
