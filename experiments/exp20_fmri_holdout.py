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
from configs.common import ADAM_BETAS, ADAM_EPS, FMRI_EPOCHS_SOTA, FMRI_LR_REST, GRAD_CLIP, LAMBDA_ORDER, LAMBDA_REG, LAMBDA_SMOOTH, LR_OUTPUT, LR_POLY, SEEDS_FMRI
from data.fmri_common import ROIS_RECONSTRUCTION
from data.fmri_loader_single_subject import load_for_fig8
from experiments.common.fmri_utils import _tensors, build_ahkan_fmri, count_params, fmri_metrics
from experiments.exp06_kan_benchmarks import build_edge_2l_kan, build_matched_1d_basiskan

def split_indices(n: int, seed: int, test_frac: float=0.2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + 1000)
    perm = rng.permutation(n)
    n_test = int(round(n * test_frac))
    idx_te = np.sort(perm[:n_test])
    idx_tr = np.sort(perm[n_test:])
    return (idx_tr, idx_te)

def fit_ahkan_holdout(y: np.ndarray, idx_tr: np.ndarray, idx_te: np.ndarray, seed: int, max_order: int, hidden: int, fractional: bool, epochs: int=FMRI_EPOCHS_SOTA, lr_scales: tuple[float, ...]=(0.5, 1.0, 1.5, 2.0)) -> tuple[float, float, float, int]:
    xt, yt = _tensors(y)
    tr_t = torch.as_tensor(idx_tr, dtype=torch.long, device=xt.device)
    y_tr_np = y[idx_tr]
    y_te_np = y[idx_te]
    best_tr_obj = float('inf')
    best_res = None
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
        final_obj = float('inf')
        for _ in range(epochs):
            mod.train()
            opt.zero_grad(set_to_none=True)
            pred_full = mod(xt)
            mse_tr = torch.mean((pred_full[tr_t] - yt[tr_t]) ** 2)
            loss = mse_tr + LAMBDA_REG * mod.regularization_loss(LAMBDA_ORDER, LAMBDA_SMOOTH)
            loss.backward()
            nn.utils.clip_grad_norm_(mod.parameters(), GRAD_CLIP)
            if all((p.grad is None or torch.isfinite(p.grad).all() for p in mod.parameters())):
                opt.step()
            sched.step()
            final_obj = float(loss.detach().item())
        if math.isfinite(final_obj) and final_obj < best_tr_obj:
            best_tr_obj = final_obj
            mod.eval()
            with torch.no_grad():
                pred_np = mod(xt).detach().cpu().numpy()
            m_tr = fmri_metrics(pred_np[idx_tr], y_tr_np)
            m_te = fmri_metrics(pred_np[idx_te], y_te_np)
            best_res = (m_tr['mse'], m_te['mse'], m_te['corr'])
    assert best_res is not None
    return (best_res[0], best_res[1], best_res[2], n_params)

def fit_kan_holdout(builder_fn, xt: torch.Tensor, yt: torch.Tensor, y_np: np.ndarray, idx_tr: np.ndarray, idx_te: np.ndarray, seed: int, epochs: int=FMRI_EPOCHS_SOTA, lr_candidates: tuple[float, ...]=(0.001, 0.003, 0.01, 0.03)) -> tuple[float, float, float, int]:
    tr_t = torch.as_tensor(idx_tr, dtype=torch.long, device=xt.device)
    x_tr, y_tr = (xt[tr_t], yt[tr_t])
    y_tr_np = y_np[idx_tr]
    y_te_np = y_np[idx_te]
    best_tr_loss = float('inf')
    best_res = None
    n_params = 0
    for lr in lr_candidates:
        mod = builder_fn(seed)
        n_params = count_params(mod)
        opt = torch.optim.Adam(mod.parameters(), lr=lr, betas=ADAM_BETAS, eps=ADAM_EPS)
        sched = CosineAnnealingLR(opt, T_max=max(epochs, 1))
        final_loss = float('inf')
        for _ in range(epochs):
            mod.train()
            opt.zero_grad(set_to_none=True)
            pred_tr = mod(x_tr)
            loss = torch.mean((pred_tr - y_tr) ** 2)
            loss.backward()
            nn.utils.clip_grad_norm_(mod.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()
            final_loss = float(loss.detach().item())
        if math.isfinite(final_loss) and final_loss < best_tr_loss:
            best_tr_loss = final_loss
            mod.eval()
            with torch.no_grad():
                pred_np = mod(xt).detach().cpu().numpy()
            m_tr = fmri_metrics(pred_np[idx_tr], y_tr_np)
            m_te = fmri_metrics(pred_np[idx_te], y_te_np)
            best_res = (m_tr['mse'], m_te['mse'], m_te['corr'])
    assert best_res is not None
    return (best_res[0], best_res[1], best_res[2], n_params)

def _log_progress(step: int, total: int, t_start: float, roi: int, bname: str, row: dict) -> None:
    elapsed = time.time() - t_start
    avg_per_step = elapsed / max(step, 1)
    eta = avg_per_step * (total - step)
    pct = 100.0 * step / total
    print(f"[{step:2d}/{total} | {pct:5.1f}%] ROI {roi} | {bname:11s} | {row['model']:18s} -> Train={row['tr_mse']:.5f}, Test={row['te_mse_mean']:.4f}±{row['te_mse_std']:.4f} (r={row['te_corr']:.4f}) | elapsed={elapsed:.0f}s, ETA={eta:.0f}s", flush=True)

def main() -> None:
    t0 = time.time()
    bundle = load_for_fig8()
    rows = []
    total_steps = len(ROIS_RECONSTRUCTION) * 2 * (4 + 4 + 5)
    step = 0
    print(f'Starting 3-seed fMRI holdout benchmark ({total_steps} model-groups, seeds={list(SEEDS_FMRI)}, device={_tensors(bundle[ROIS_RECONSTRUCTION[0]].bold)[0].device})...', flush=True)
    for roi in ROIS_RECONSTRUCTION:
        y = bundle[roi].bold
        xt, yt = _tensors(y)
        splits = {s: split_indices(len(y), s, 0.2) for s in SEEDS_FMRI}
        print(f'\n=== ROI {roi} (N={len(y)}: 361 train, 90 held-out test) ===', flush=True)
        for hidden, bname, h1, g1, h2, b2 in ((8, 'Equal (d=8)', 48, 120, 20, 12), (24, 'Full (d=24)', 196, 224, 50, 16)):
            for mlabel, r, frac in (('A-HKAN-2', 2, False), ('A-HKAN-3', 3, False), ('AF-HKAN-2', 2, True), ('AF-HKAN-3', 3, True)):
                tr_mses, te_mses, te_corrs = ([], [], [])
                n_p = 0
                for s in SEEDS_FMRI:
                    itr, ite = splits[s]
                    tr_m, te_m, te_c, n_p = fit_ahkan_holdout(y, itr, ite, s, max_order=r, hidden=hidden, fractional=frac)
                    tr_mses.append(tr_m)
                    te_mses.append(te_m)
                    te_corrs.append(te_c)
                row = {'roi': f'ROI {roi}', 'budget': bname, 'model': mlabel, 'P': n_p, 'tr_mse': float(np.mean(tr_mses)), 'te_mse_mean': float(np.mean(te_mses)), 'te_mse_std': float(np.std(te_mses)), 'te_corr': float(np.mean(te_corrs))}
                rows.append(row)
                step += 1
                _log_progress(step, total_steps, t0, roi, bname, row)
            for name in ('Sine-KAN', 'BSpline-KAN', 'Fourier-KAN', 'ReLU-KAN'):
                tr_mses, te_mses, te_corrs = ([], [], [])
                n_p = 0
                for s in SEEDS_FMRI:
                    itr, ite = splits[s]
                    tr_m, te_m, te_c, n_p = fit_kan_holdout(lambda sd, _n=name, _h=h1, _g=g1: build_matched_1d_basiskan(_n, hidden=_h, grid=_g, seed=sd, domain=(0.0, 1.0)), xt, yt, y, itr, ite, s)
                    tr_mses.append(tr_m)
                    te_mses.append(te_m)
                    te_corrs.append(te_c)
                row = {'roi': f'ROI {roi}', 'budget': bname, 'model': f'{name} (1L)', 'P': n_p, 'tr_mse': float(np.mean(tr_mses)), 'te_mse_mean': float(np.mean(te_mses)), 'te_mse_std': float(np.std(te_mses)), 'te_corr': float(np.mean(te_corrs))}
                rows.append(row)
                step += 1
                _log_progress(step, total_steps, t0, roi, bname, row)
            for fam in ('TrueBSpline', 'Fourier', 'Wavelet', 'ReLU', 'Sine'):
                tr_mses, te_mses, te_corrs = ([], [], [])
                n_p = 0
                for s in SEEDS_FMRI:
                    itr, ite = splits[s]
                    tr_m, te_m, te_c, n_p = fit_kan_holdout(lambda sd, _f=fam, _h=h2, _b=b2: build_edge_2l_kan(_f, hidden=_h, n_basis=_b, seed=sd, domain=(0.0, 1.0)), xt, yt, y, itr, ite, s)
                    tr_mses.append(tr_m)
                    te_mses.append(te_m)
                    te_corrs.append(te_c)
                row = {'roi': f'ROI {roi}', 'budget': bname, 'model': f'{fam}-KAN (2L)', 'P': n_p, 'tr_mse': float(np.mean(tr_mses)), 'te_mse_mean': float(np.mean(te_mses)), 'te_mse_std': float(np.std(te_mses)), 'te_corr': float(np.mean(te_corrs))}
                rows.append(row)
                step += 1
                _log_progress(step, total_steps, t0, roi, bname, row)
    out_dir = ROOT / 'outputs' / 'revision'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / 'rev12_fmri_holdout_3seeds.csv'
    with out_csv.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'\nDone in {time.time() - t0:.1f}s. Saved -> {out_csv}\n', flush=True)
    for roi in ('ROI 24', 'ROI 52', 'ROI 12'):
        for b in ('Equal (d=8)', 'Full (d=24)'):
            print(f'--- {roi} | {b} ---')
            sub = [r for r in rows if r['roi'] == roi and r['budget'] == b]
            best_te = min((r['te_mse_mean'] for r in sub))
            for r in sub:
                mark = ' <-- BEST' if abs(r['te_mse_mean'] - best_te) < 1e-12 else ''
                print(f"  {r['model']:18s} (P={r['P']:5d}) | train_MSE={r['tr_mse']:.5f} | TEST_MSE={r['te_mse_mean']:.4f}±{r['te_mse_std']:.4f} | TEST_corr={r['te_corr']:.4f}{mark}")
if __name__ == '__main__':
    main()
