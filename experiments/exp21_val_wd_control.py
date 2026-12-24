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
from configs.common import ADAM_BETAS, ADAM_EPS, FMRI_EPOCHS_SOTA, GRAD_CLIP, SEEDS_FMRI, SEEDS_SHORT
from data.fmri_common import ROIS_RECONSTRUCTION
from data.fmri_loader_single_subject import load_for_fig8
from data.synthetic_functions import SOTA_COMPARISON
from experiments.common.fmri_utils import _tensors, count_params, fmri_metrics
from experiments.exp06_kan_benchmarks import build_edge_2l_kan, build_matched_1d_basiskan
from experiments.exp20_fmri_holdout import split_indices
from experiments.common.train_utils import make_data, metrics
WEIGHT_DECAY = 0.0003
LR_CANDIDATES = (0.001, 0.003, 0.01, 0.03)

def _train_eval_one(builder_fn, x_tr: torch.Tensor, y_tr: torch.Tensor, x_ev: torch.Tensor, seed: int, lr: float, epochs: int=300, weight_decay: float=WEIGHT_DECAY) -> tuple[np.ndarray, int]:
    mod = builder_fn(seed)
    n_p = count_params(mod)
    opt = torch.optim.Adam(mod.parameters(), lr=lr, weight_decay=weight_decay, betas=ADAM_BETAS, eps=ADAM_EPS)
    sched = CosineAnnealingLR(opt, T_max=max(epochs, 1))
    for _ in range(epochs):
        mod.train()
        opt.zero_grad(set_to_none=True)
        pred = mod(x_tr)
        loss = torch.mean((pred - y_tr) ** 2)
        loss.backward()
        nn.utils.clip_grad_norm_(mod.parameters(), GRAD_CLIP)
        opt.step()
        sched.step()
    mod.eval()
    with torch.no_grad():
        out = mod(x_ev).detach().cpu().numpy()
    return (out, n_p)

def fit_val_wd_control(builder_fn, x_train: torch.Tensor, y_train: torch.Tensor, x_test: torch.Tensor, y_test_np: np.ndarray, seed: int, epochs: int=300, is_fmri: bool=False) -> tuple[float, float, float, int, float]:
    n_tr = x_train.shape[0]
    rng = np.random.default_rng(seed + 5000)
    perm = rng.permutation(n_tr)
    n_val = max(1, int(round(0.2 * n_tr)))
    val_idx = np.sort(perm[:n_val])
    sub_idx = np.sort(perm[n_val:])
    dev = x_train.device
    sub_t = torch.as_tensor(sub_idx, dtype=torch.long, device=dev)
    val_t = torch.as_tensor(val_idx, dtype=torch.long, device=dev)
    y_val_np = y_train[val_t].detach().cpu().numpy()
    best_val_mse = float('inf')
    best_lr = LR_CANDIDATES[0]
    for lr in LR_CANDIDATES:
        pred_val, _ = _train_eval_one(builder_fn, x_train[sub_t], y_train[sub_t], x_train[val_t], seed, lr, epochs=epochs)
        v_mse = float(np.mean((pred_val - y_val_np) ** 2))
        if math.isfinite(v_mse) and v_mse < best_val_mse:
            best_val_mse = v_mse
            best_lr = lr
    pred_tr, n_p = _train_eval_one(builder_fn, x_train, y_train, x_train, seed, best_lr, epochs=epochs)
    pred_te, _ = _train_eval_one(builder_fn, x_train, y_train, x_test, seed, best_lr, epochs=epochs)
    tr_mse = float(np.mean((pred_tr - y_train.detach().cpu().numpy()) ** 2))
    if is_fmri:
        m = fmri_metrics(pred_te, y_test_np)
        return (tr_mse, float(m['mse']), float(m['corr']), n_p, best_lr)
    m = metrics(pred_te, y_test_np)
    return (tr_mse, float(m['mse']), float(m['r2']), n_p, best_lr)

def main() -> None:
    t0 = time.time()
    rows = []
    print('=== Part A: Synthetic T6-T8 (300 ep, weight_decay=3e-4 + 80/20 val-split LR) ===', flush=True)
    edge_families = ('Sine', 'BSpline', 'TrueBSpline', 'Fourier', 'Wavelet', 'ReLU', 'RBF')
    for tname, fn in SOTA_COMPARISON.items():
        syn_data = []
        for s in SEEDS_SHORT:
            d = make_data(fn, s)
            syn_data.append((s, d.x_train, d.y_train, d.x_test, d.y_test.detach().cpu().numpy()))
        for fam in edge_families:
            tr_mses, te_mses, scores, lrs = ([], [], [], [])
            n_p = 0
            for s, xtr, ytr, xte, yte_np in syn_data:
                tr_m, te_m, sc, n_p, lr = fit_val_wd_control(lambda sd, _f=fam: build_edge_2l_kan(_f, hidden=16, n_basis=10, seed=sd), xtr, ytr, xte, yte_np, s, epochs=300, is_fmri=False)
                tr_mses.append(tr_m)
                te_mses.append(te_m)
                scores.append(sc)
                lrs.append(lr)
            row = {'benchmark': 'Synthetic_300ep', 'task': tname, 'model': f'{fam}-KAN (2L)', 'params': n_p, 'train_mse': float(np.mean(tr_mses)), 'test_mse_mean': float(np.mean(te_mses)), 'test_mse_std': float(np.std(te_mses)), 'score_name': 'R2', 'score_mean': float(np.mean(scores)), 'lrs': str(lrs)}
            rows.append(row)
            print(f"  {tname:18s} | {row['model']:20s} | TestMSE={row['test_mse_mean']:.4f}±{row['test_mse_std']:.4f} | R2={row['score_mean']:.4f} | lrs={lrs} | elapsed={time.time() - t0:.0f}s", flush=True)
    print('\n=== Part B: Held-Out fMRI (d=8 equal budget, 300 ep, weight_decay=3e-4 + 80/20 val-split LR) ===', flush=True)
    bundle = load_for_fig8()
    for roi in ROIS_RECONSTRUCTION:
        y = bundle[roi].bold
        xt, yt = _tensors(y)
        splits = {s: split_indices(len(y), s, 0.2) for s in SEEDS_FMRI}
        for name in ('Sine-KAN', 'BSpline-KAN', 'Fourier-KAN', 'ReLU-KAN'):
            tr_mses, te_mses, corrs, lrs = ([], [], [], [])
            n_p = 0
            for s in SEEDS_FMRI:
                itr, ite = splits[s]
                tr_t = torch.as_tensor(itr, dtype=torch.long, device=xt.device)
                te_t = torch.as_tensor(ite, dtype=torch.long, device=xt.device)
                tr_m, te_m, cr, n_p, lr = fit_val_wd_control(lambda sd, _n=name: build_matched_1d_basiskan(_n, hidden=48, grid=120, seed=sd, domain=(0.0, 1.0)), xt[tr_t], yt[tr_t], xt[te_t], y[ite], s, epochs=FMRI_EPOCHS_SOTA, is_fmri=True)
                tr_mses.append(tr_m)
                te_mses.append(te_m)
                corrs.append(cr)
                lrs.append(lr)
            row = {'benchmark': 'fMRI_Holdout_d8', 'task': f'ROI {roi}', 'model': f'{name} (1L)', 'params': n_p, 'train_mse': float(np.mean(tr_mses)), 'test_mse_mean': float(np.mean(te_mses)), 'test_mse_std': float(np.std(te_mses)), 'score_name': 'Corr', 'score_mean': float(np.mean(corrs)), 'lrs': str(lrs)}
            rows.append(row)
            print(f"  ROI {roi} | {row['model']:20s} | TrainMSE={row['train_mse']:.5f} | TestMSE={row['test_mse_mean']:.4f}±{row['test_mse_std']:.4f} | Corr={row['score_mean']:.4f} | elapsed={time.time() - t0:.0f}s", flush=True)
        for fam in ('TrueBSpline', 'Fourier', 'Wavelet', 'ReLU', 'Sine'):
            tr_mses, te_mses, corrs, lrs = ([], [], [], [])
            n_p = 0
            for s in SEEDS_FMRI:
                itr, ite = splits[s]
                tr_t = torch.as_tensor(itr, dtype=torch.long, device=xt.device)
                te_t = torch.as_tensor(ite, dtype=torch.long, device=xt.device)
                tr_m, te_m, cr, n_p, lr = fit_val_wd_control(lambda sd, _f=fam: build_edge_2l_kan(_f, hidden=20, n_basis=12, seed=sd, domain=(0.0, 1.0)), xt[tr_t], yt[tr_t], xt[te_t], y[ite], s, epochs=FMRI_EPOCHS_SOTA, is_fmri=True)
                tr_mses.append(tr_m)
                te_mses.append(te_m)
                corrs.append(cr)
                lrs.append(lr)
            row = {'benchmark': 'fMRI_Holdout_d8', 'task': f'ROI {roi}', 'model': f'{fam}-KAN (2L)', 'params': n_p, 'train_mse': float(np.mean(tr_mses)), 'test_mse_mean': float(np.mean(te_mses)), 'test_mse_std': float(np.std(te_mses)), 'score_name': 'Corr', 'score_mean': float(np.mean(corrs)), 'lrs': str(lrs)}
            rows.append(row)
            print(f"  ROI {roi} | {row['model']:20s} | TrainMSE={row['train_mse']:.5f} | TestMSE={row['test_mse_mean']:.4f}±{row['test_mse_std']:.4f} | Corr={row['score_mean']:.4f} | elapsed={time.time() - t0:.0f}s", flush=True)
    out_csv = ROOT / 'outputs' / 'revision' / 'rev13_regularized_val_control.csv'
    with out_csv.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'\nDone in {time.time() - t0:.1f}s. Saved -> {out_csv}', flush=True)
if __name__ == '__main__':
    main()
