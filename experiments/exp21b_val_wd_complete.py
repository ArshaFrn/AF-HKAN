from __future__ import annotations
import csv
import math
import sys
import time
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
from experiments.exp06_kan_benchmarks import build_edge_2l_kan, build_matched_1d_basiskan
from experiments.exp20_fmri_holdout import split_indices
from experiments.exp21_val_wd_control import fit_val_wd_control
from experiments.common.train_utils import _lerp_to, ahkan_predict, build_ahkan, make_data, metrics
WEIGHT_DECAY = 0.0003
LR_SCALES = (0.5, 1.0, 1.5, 2.0)

def _fit_ahkan_1d_single(fn_seed_data, max_order: int, fractional: bool, seed: int, train_idx: torch.Tensor, eval_x: torch.Tensor, scale: float, epochs: int=300, weight_decay: float=WEIGHT_DECAY) -> tuple[torch.Tensor, int]:
    lo, hi = DOMAIN
    x_g = torch.linspace(lo, hi, N_AHKAN_GRID, device=train_idx.device, dtype=fn_seed_data.x_train.dtype)
    mod = build_ahkan(max_order=max_order, adaptive_order=False, seed=seed, kernel_kind='laplacian', fractional_hilbert=fractional)
    n_p = count_params(mod)
    poly, out, rest = mod.parameter_groups()
    groups = []
    if poly:
        groups.append({'params': poly, 'lr': LR_POLY * scale})
    if out:
        groups.append({'params': out, 'lr': LR_OUTPUT * scale})
    if rest:
        groups.append({'params': rest, 'lr': LR_POLY * scale})
    opt = torch.optim.Adam(groups, betas=ADAM_BETAS, eps=ADAM_EPS, weight_decay=weight_decay)
    sched = CosineAnnealingLR(opt, T_max=max(epochs, 1))
    x_sub = fn_seed_data.x_train[train_idx]
    y_sub = fn_seed_data.y_train[train_idx]
    for _ in range(epochs):
        mod.train()
        opt.zero_grad(set_to_none=True)
        pred_g = mod(x_g)
        pred = _lerp_to(x_g, pred_g, x_sub)
        mse = torch.mean((pred - y_sub) ** 2)
        loss = mse + LAMBDA_REG * mod.regularization_loss(LAMBDA_ORDER, LAMBDA_SMOOTH)
        loss.backward()
        nn.utils.clip_grad_norm_(mod.parameters(), GRAD_CLIP)
        if all((p.grad is None or torch.isfinite(p.grad).all() for p in mod.parameters())):
            opt.step()
        sched.step()
    mod.eval()
    with torch.no_grad():
        pred_ev = ahkan_predict(mod, eval_x)
    return (pred_ev, n_p)

def run_ahkan_1d_val_control(fn, seed: int, max_order: int, fractional: bool, epochs: int=300) -> tuple[float, float, float, int, float]:
    d = make_data(fn, seed)
    n_tr = d.x_train.shape[0]
    rng = np.random.default_rng(seed + 5000)
    perm = rng.permutation(n_tr)
    n_val = max(1, int(round(0.2 * n_tr)))
    val_idx = torch.as_tensor(np.sort(perm[:n_val]), dtype=torch.long, device=d.x_train.device)
    sub_idx = torch.as_tensor(np.sort(perm[n_val:]), dtype=torch.long, device=d.x_train.device)
    best_val_mse = float('inf')
    best_scale = LR_SCALES[0]
    for sc in LR_SCALES:
        pred_val, _ = _fit_ahkan_1d_single(d, max_order, fractional, seed, sub_idx, d.x_train[val_idx], sc, epochs=epochs)
        v_mse = float(torch.mean((pred_val - d.y_train[val_idx]) ** 2).item())
        if math.isfinite(v_mse) and v_mse < best_val_mse:
            best_val_mse = v_mse
            best_scale = sc
    full_idx = torch.arange(n_tr, dtype=torch.long, device=d.x_train.device)
    pred_tr, n_p = _fit_ahkan_1d_single(d, max_order, fractional, seed, full_idx, d.x_train, best_scale, epochs=epochs)
    pred_te, _ = _fit_ahkan_1d_single(d, max_order, fractional, seed, full_idx, d.x_test, best_scale, epochs=epochs)
    tr_mse = float(torch.mean((pred_tr - d.y_train) ** 2).item())
    m = metrics(pred_te.cpu().numpy(), d.y_test.cpu().numpy())
    return (tr_mse, float(m['mse']), float(m['r2']), n_p, best_scale)

def _fit_ahkan_fmri_single(xt: torch.Tensor, yt: torch.Tensor, fit_indices: torch.Tensor, eval_indices: torch.Tensor, seed: int, max_order: int, hidden: int, fractional: bool, scale: float, epochs: int=FMRI_EPOCHS_SOTA, weight_decay: float=WEIGHT_DECAY) -> tuple[np.ndarray, int]:
    mod = build_ahkan_fmri(max_order=max_order, seed=seed, hidden=hidden, adaptive_order=False, fractional_hilbert=fractional)
    n_p = count_params(mod)
    poly, out, rest = mod.parameter_groups()
    groups = []
    if poly:
        groups.append({'params': poly, 'lr': LR_POLY * scale})
    if out:
        groups.append({'params': out, 'lr': LR_OUTPUT * scale})
    if rest:
        groups.append({'params': rest, 'lr': FMRI_LR_REST * scale})
    opt = torch.optim.Adam(groups, betas=ADAM_BETAS, eps=ADAM_EPS, weight_decay=weight_decay)
    sched = CosineAnnealingLR(opt, T_max=max(epochs, 1))
    for _ in range(epochs):
        mod.train()
        opt.zero_grad(set_to_none=True)
        pred_full = mod(xt)
        mse = torch.mean((pred_full[fit_indices] - yt[fit_indices]) ** 2)
        loss = mse + LAMBDA_REG * mod.regularization_loss(LAMBDA_ORDER, LAMBDA_SMOOTH)
        loss.backward()
        nn.utils.clip_grad_norm_(mod.parameters(), GRAD_CLIP)
        if all((p.grad is None or torch.isfinite(p.grad).all() for p in mod.parameters())):
            opt.step()
        sched.step()
    mod.eval()
    with torch.no_grad():
        pred_ev = mod(xt)[eval_indices].detach().cpu().numpy()
    return (pred_ev, n_p)

def run_ahkan_fmri_val_control(y: np.ndarray, idx_tr: np.ndarray, idx_te: np.ndarray, seed: int, max_order: int, hidden: int, fractional: bool, epochs: int=FMRI_EPOCHS_SOTA) -> tuple[float, float, float, int, float]:
    xt, yt = _tensors(y)
    n_tr = len(idx_tr)
    rng = np.random.default_rng(seed + 5000)
    perm = rng.permutation(n_tr)
    n_val = max(1, int(round(0.2 * n_tr)))
    val_local = np.sort(perm[:n_val])
    sub_local = np.sort(perm[n_val:])
    sub_t = torch.as_tensor(idx_tr[sub_local], dtype=torch.long, device=xt.device)
    val_t = torch.as_tensor(idx_tr[val_local], dtype=torch.long, device=xt.device)
    tr_t = torch.as_tensor(idx_tr, dtype=torch.long, device=xt.device)
    te_t = torch.as_tensor(idx_te, dtype=torch.long, device=xt.device)
    best_val_mse = float('inf')
    best_scale = LR_SCALES[0]
    for sc in LR_SCALES:
        pred_val, _ = _fit_ahkan_fmri_single(xt, yt, sub_t, val_t, seed, max_order, hidden, fractional, sc, epochs=epochs)
        v_mse = float(np.mean((pred_val - y[idx_tr[val_local]]) ** 2))
        if math.isfinite(v_mse) and v_mse < best_val_mse:
            best_val_mse = v_mse
            best_scale = sc
    pred_tr, n_p = _fit_ahkan_fmri_single(xt, yt, tr_t, tr_t, seed, max_order, hidden, fractional, best_scale, epochs=epochs)
    pred_te, _ = _fit_ahkan_fmri_single(xt, yt, tr_t, te_t, seed, max_order, hidden, fractional, best_scale, epochs=epochs)
    tr_mse = float(np.mean((pred_tr - y[idx_tr]) ** 2))
    m_te = fmri_metrics(pred_te, y[idx_te])
    return (tr_mse, float(m_te['mse']), float(m_te['corr']), n_p, best_scale)

def main() -> None:
    t0 = time.time()
    rows = []
    configs = (('A-HKAN-2', 2, False), ('A-HKAN-3', 3, False), ('AF-HKAN-2', 2, True), ('AF-HKAN-3', 3, True))
    print('=== Part A: Synthetic T6-T8 (A-HKAN & AF-HKAN, 300 ep, wd=3e-4 + 80/20 val-split LR) ===', flush=True)
    for tname, fn in SOTA_COMPARISON.items():
        for mname, r, frac in configs:
            tr_m, te_m, r2s, lrs = ([], [], [], [])
            n_p = 0
            for s in SEEDS_SHORT:
                tr, te, sc, n_p, lr = run_ahkan_1d_val_control(fn, s, r, frac, epochs=300)
                tr_m.append(tr)
                te_m.append(te)
                r2s.append(sc)
                lrs.append(lr)
            row = {'benchmark': 'Synthetic_300ep', 'task': tname, 'model': mname, 'params': n_p, 'train_mse': float(np.mean(tr_m)), 'test_mse_mean': float(np.mean(te_m)), 'test_mse_std': float(np.std(te_m)), 'score_name': 'R2', 'score_mean': float(np.mean(r2s)), 'lrs': str(lrs)}
            rows.append(row)
            print(f"  {tname:18s} | {mname:10s} | P={n_p:5d} | TestMSE={row['test_mse_mean']:.4f}±{row['test_mse_std']:.4f} | R2={row['score_mean']:.4f} | scales={lrs} | elapsed={time.time() - t0:.0f}s", flush=True)
    print('\n=== Part B: Held-Out fMRI (d=8, A-HKAN & AF-HKAN + Missing KANs, 300 ep, wd=3e-4 + val-LR) ===', flush=True)
    bundle = load_for_fig8()
    for roi in ROIS_RECONSTRUCTION:
        y = bundle[roi].bold
        xt, yt = _tensors(y)
        splits = {s: split_indices(len(y), s, 0.2) for s in SEEDS_FMRI}
        for mname, r, frac in configs:
            tr_m, te_m, crs, lrs = ([], [], [], [])
            n_p = 0
            for s in SEEDS_FMRI:
                itr, ite = splits[s]
                tr, te, cr, n_p, lr = run_ahkan_fmri_val_control(y, itr, ite, s, max_order=r, hidden=8, fractional=frac, epochs=FMRI_EPOCHS_SOTA)
                tr_m.append(tr)
                te_m.append(te)
                crs.append(cr)
                lrs.append(lr)
            row = {'benchmark': 'fMRI_Holdout_d8', 'task': f'ROI {roi}', 'model': mname, 'params': n_p, 'train_mse': float(np.mean(tr_m)), 'test_mse_mean': float(np.mean(te_m)), 'test_mse_std': float(np.std(te_m)), 'score_name': 'Corr', 'score_mean': float(np.mean(crs)), 'lrs': str(lrs)}
            rows.append(row)
            print(f"  ROI {roi} | {mname:10s} | P={n_p:5d} | TestMSE={row['test_mse_mean']:.4f}±{row['test_mse_std']:.4f} | Corr={row['score_mean']:.4f} | scales={lrs} | elapsed={time.time() - t0:.0f}s", flush=True)
        for name in ('Wavelet-KAN', 'RBF-KAN'):
            tr_m, te_m, crs, lrs = ([], [], [], [])
            n_p = 0
            for s in SEEDS_FMRI:
                itr, ite = splits[s]
                tr_t = torch.as_tensor(itr, dtype=torch.long, device=xt.device)
                te_t = torch.as_tensor(ite, dtype=torch.long, device=xt.device)
                tr, te, cr, n_p, lr = fit_val_wd_control(lambda sd, _n=name: build_matched_1d_basiskan(_n, hidden=48, grid=120, seed=sd, domain=(0.0, 1.0)), xt[tr_t], yt[tr_t], xt[te_t], y[ite], s, epochs=FMRI_EPOCHS_SOTA, is_fmri=True)
                tr_m.append(tr)
                te_m.append(te)
                crs.append(cr)
                lrs.append(lr)
            row = {'benchmark': 'fMRI_Holdout_d8_ExtraKAN', 'task': f'ROI {roi}', 'model': f'{name} (1L)', 'params': n_p, 'train_mse': float(np.mean(tr_m)), 'test_mse_mean': float(np.mean(te_m)), 'test_mse_std': float(np.std(te_m)), 'score_name': 'Corr', 'score_mean': float(np.mean(crs)), 'lrs': str(lrs)}
            rows.append(row)
            print(f"  ROI {roi} | {row['model']:16s} | TestMSE={row['test_mse_mean']:.4f}±{row['test_mse_std']:.4f} | Corr={row['score_mean']:.4f} | elapsed={time.time() - t0:.0f}s", flush=True)
        for fam in ('BSpline', 'RBF'):
            tr_m, te_m, crs, lrs = ([], [], [], [])
            n_p = 0
            for s in SEEDS_FMRI:
                itr, ite = splits[s]
                tr_t = torch.as_tensor(itr, dtype=torch.long, device=xt.device)
                te_t = torch.as_tensor(ite, dtype=torch.long, device=xt.device)
                tr, te, cr, n_p, lr = fit_val_wd_control(lambda sd, _f=fam: build_edge_2l_kan(_f, hidden=20, n_basis=12, seed=sd, domain=(0.0, 1.0)), xt[tr_t], yt[tr_t], xt[te_t], y[ite], s, epochs=FMRI_EPOCHS_SOTA, is_fmri=True)
                tr_m.append(tr)
                te_m.append(te)
                crs.append(cr)
                lrs.append(lr)
            row = {'benchmark': 'fMRI_Holdout_d8_ExtraKAN', 'task': f'ROI {roi}', 'model': f'{fam}-KAN (2L)', 'params': n_p, 'train_mse': float(np.mean(tr_m)), 'test_mse_mean': float(np.mean(te_m)), 'test_mse_std': float(np.std(te_m)), 'score_name': 'Corr', 'score_mean': float(np.mean(crs)), 'lrs': str(lrs)}
            rows.append(row)
            print(f"  ROI {roi} | {row['model']:16s} | TestMSE={row['test_mse_mean']:.4f}±{row['test_mse_std']:.4f} | Corr={row['score_mean']:.4f} | elapsed={time.time() - t0:.0f}s", flush=True)
    out_csv = ROOT / 'outputs' / 'revision' / 'rev14_table_c23_ahkan.csv'
    with out_csv.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'\nDone in {time.time() - t0:.1f}s. Saved -> {out_csv}', flush=True)
if __name__ == '__main__':
    main()
