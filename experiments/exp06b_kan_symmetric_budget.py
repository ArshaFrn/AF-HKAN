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
from configs.common import ADAM_BETAS, ADAM_EPS, DOMAIN, FMRI_EPOCHS_SOTA, FMRI_LR_REST, GRAD_CLIP, LAMBDA_ORDER, LAMBDA_REG, LAMBDA_SMOOTH, LR_OUTPUT, LR_POLY, N_AHKAN_GRID, SEEDS_FMRI, SEEDS_SHORT
from data.fmri_common import ROIS_RECONSTRUCTION
from data.fmri_loader_single_subject import load_for_fig8
from data.synthetic_functions import SOTA_COMPARISON
from experiments.common.fmri_utils import _tensors, build_ahkan_fmri, count_params, fmri_metrics
from experiments.exp06_kan_benchmarks import build_edge_2l_kan, fit_backprop_tuned
from experiments.common.train_utils import _lerp_to, ahkan_predict, build_ahkan, make_data, metrics

def _fit_ahkan_1d_symmetric(fn, seed: int, max_order: int, fractional: bool, epochs: int, lr_scales: tuple[float, ...]=(0.5, 1.0, 1.5, 2.0)) -> tuple[float, float, float, int, float]:
    data = make_data(fn, seed)
    lo, hi = DOMAIN
    x_g = torch.linspace(lo, hi, N_AHKAN_GRID, device=data.x_train.device, dtype=data.x_train.dtype)
    best_tr_loss = float('inf')
    best_metrics = None
    best_scale = 1.0
    n_params = 0
    for scale in lr_scales:
        mod = build_ahkan(max_order=max_order, adaptive_order=False, seed=seed, kernel_kind='laplacian', fractional_hilbert=fractional)
        n_params = count_params(mod)
        poly, output, rest = mod.parameter_groups()
        groups = []
        if poly:
            groups.append({'params': poly, 'lr': LR_POLY * scale})
        if output:
            groups.append({'params': output, 'lr': LR_OUTPUT * scale})
        if rest:
            groups.append({'params': rest, 'lr': LR_POLY * scale})
        opt = torch.optim.Adam(groups, betas=ADAM_BETAS, eps=ADAM_EPS)
        sched = CosineAnnealingLR(opt, T_max=max(epochs, 1))
        final_loss = float('inf')
        for _ in range(epochs):
            mod.train()
            opt.zero_grad(set_to_none=True)
            pred_g = mod(x_g)
            pred = _lerp_to(x_g, pred_g, data.x_train)
            mse = torch.mean((pred - data.y_train) ** 2)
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
            mod.eval()
            with torch.no_grad():
                y_test = ahkan_predict(mod, data.x_test).cpu().numpy()
            best_metrics = metrics(y_test, data.y_test.cpu().numpy())
    assert best_metrics is not None
    return (best_metrics['mse'], best_metrics['mae'], best_metrics['r2'], n_params, best_scale)

def _fit_ahkan_fmri_symmetric(y: np.ndarray, seed: int, max_order: int, hidden: int, fractional: bool, epochs: int=FMRI_EPOCHS_SOTA, lr_scales: tuple[float, ...]=(0.5, 1.0, 1.5, 2.0)) -> tuple[float, float, int, float]:
    xt, yt = _tensors(y)
    best_tr_loss = float('inf')
    best_res = None
    best_scale = 1.0
    n_params = 0
    for scale in lr_scales:
        mod = build_ahkan_fmri(max_order=max_order, seed=seed, hidden=hidden, adaptive_order=False, fractional_hilbert=fractional)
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
            pred = mod(xt)
            mse = torch.mean((pred - yt) ** 2)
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
            mod.eval()
            with torch.no_grad():
                pred_np = mod(xt).detach().cpu().numpy()
            m = fmri_metrics(pred_np, y)
            best_res = (m['mse'], m['corr'])
    assert best_res is not None
    return (best_res[0], best_res[1], n_params, best_scale)

def main() -> None:
    out_dir = ROOT / 'outputs' / 'revision'
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_syn = []
    rows_fmri = []
    print('=== Part A: Symmetric 100ep and 300ep on T6-T8 (equal LR tuning & CosineAnnealingLR) ===', flush=True)
    edge_families = ('Sine', 'BSpline', 'TrueBSpline', 'Fourier', 'Wavelet', 'ReLU', 'RBF')
    for tname, fn in SOTA_COMPARISON.items():
        print(f'  [Part A] target={tname}', flush=True)
        syn_data = []
        for seed in SEEDS_SHORT:
            d = make_data(fn, seed)
            syn_data.append((seed, d.x_train, d.y_train, d.x_test, d.y_test))
        for epochs in (100, 300):
            for mlabel, r, frac in (('A-HKAN-r2', 2, False), ('A-HKAN-r3', 3, False), ('AF-HKAN-r2', 2, True), ('AF-HKAN-r3', 3, True)):
                mses, maes, r2s = ([], [], [])
                n_p = 0
                for seed in SEEDS_SHORT:
                    mse, mae, r2, n_p, _ = _fit_ahkan_1d_symmetric(fn, seed, r, frac, epochs=epochs)
                    mses.append(mse)
                    maes.append(mae)
                    r2s.append(r2)
                rows_syn.append({'target': tname, 'epochs': epochs, 'model': mlabel, 'params': n_p, 'mse_mean': float(np.mean(mses)), 'mse_std': float(np.std(mses)), 'mae_mean': float(np.mean(maes)), 'r2_mean': float(np.mean(r2s))})
            for fam in edge_families:
                mses, maes, r2s = ([], [], [])
                n_p = 0
                for s, xtr, ytr, xev, yev in syn_data:
                    mse, mae, r2, n_p, _ = fit_backprop_tuned(lambda sd, _f=fam: build_edge_2l_kan(_f, hidden=16, n_basis=10, seed=sd), xtr, ytr, xev, yev, s, epochs=epochs)
                    mses.append(mse)
                    maes.append(mae)
                    r2s.append(r2)
                rows_syn.append({'target': tname, 'epochs': epochs, 'model': f'{fam}-KAN(2L-matched)', 'params': n_p, 'mse_mean': float(np.mean(mses)), 'mse_std': float(np.std(mses)), 'mae_mean': float(np.mean(maes)), 'r2_mean': float(np.mean(r2s))})
    csv_syn = out_dir / 'rev05b_symmetric_synthetic.csv'
    with csv_syn.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_syn[0].keys()))
        w.writeheader()
        w.writerows(rows_syn)
    print(f'Saved {csv_syn}', flush=True)
    print('\n=== Part B: Symmetric 300ep + 4-LR tuning for A-HKAN & AF-HKAN on fMRI ===', flush=True)
    bundle = load_for_fig8()
    for roi in ROIS_RECONSTRUCTION:
        print(f'  [Part B] ROI {roi}', flush=True)
        y = bundle[roi].bold
        for hidden in (8, 24):
            for mlabel, r, frac in (('A-HKAN-r2', 2, False), ('A-HKAN-r3', 3, False), ('AF-HKAN-r2', 2, True), ('AF-HKAN-r3', 3, True)):
                mses, corrs = ([], [])
                n_p = 0
                for seed in SEEDS_FMRI:
                    mse, corr, n_p, _ = _fit_ahkan_fmri_symmetric(y, seed, max_order=r, hidden=hidden, fractional=frac, epochs=300)
                    mses.append(mse)
                    corrs.append(corr)
                rows_fmri.append({'roi': f'ROI_{roi}', 'budget': f'd={hidden}', 'epochs': 300, 'model': f'{mlabel}(d={hidden},300ep-tuned)', 'params': n_p, 'mse_mean': float(np.mean(mses)), 'mse_std': float(np.std(mses)), 'corr_mean': float(np.mean(corrs))})
    csv_fmri = out_dir / 'rev05b_symmetric_fmri.csv'
    with csv_fmri.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_fmri[0].keys()))
        w.writeheader()
        w.writerows(rows_fmri)
    print('\n--- Symmetric Synthetic Summary ---')
    for r in rows_syn:
        print(f"{r['target']:20s} | {r['epochs']:3d}ep | {r['model']:26s} (P={r['params']:4d}) | MSE={r['mse_mean']:.4f}±{r['mse_std']:.4f} | R2={r['r2_mean']:.4f}")
    print('\n--- Symmetric fMRI (300ep tuned) Summary ---')
    for r in rows_fmri:
        print(f"{r['roi']:6s} | {r['budget']:4s} | {r['model']:28s} (P={r['params']:5d}) | MSE={r['mse_mean']:.4f}±{r['mse_std']:.4f} | corr={r['corr_mean']:.4f}")
    print(f'Saved {csv_fmri}', flush=True)
if __name__ == '__main__':
    main()
