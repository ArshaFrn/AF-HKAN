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
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from configs.common import ADAM_BETAS, ADAM_EPS, DOMAIN, FMRI_EPOCHS_RECON, FMRI_G, GRAD_CLIP, SEEDS_FMRI, SEEDS_SHORT, device
from data.fmri_common import ROIS_RECONSTRUCTION
from data.fmri_loader_single_subject import load_for_fig8
from data.synthetic_functions import SOTA_COMPARISON
from experiments.common.baselines import BasisKAN, FourierKAN, GaussianApproxBSplineKAN, GaussianRBFKAN, MorletWaveletKAN, ReluKAN, SineGaussianKAN, _DomainWrapper, build_sota
from experiments.common.fmri_utils import _tensors, count_params, fmri_metrics, train_ahkan_series
from experiments.common.train_utils import make_data, metrics, set_seed, train_ahkan

def bspline_basis(x: torch.Tensor, grid: torch.Tensor, k: int=3) -> torch.Tensor:
    x = x.unsqueeze(-1)
    bases = ((x >= grid[:-1]) & (x < grid[1:])).to(x.dtype)
    bases[..., -1] = torch.where(x[..., 0] >= grid[-k - 2], torch.ones_like(bases[..., -1]), bases[..., -1])
    for d in range(1, k + 1):
        left_num = x - grid[:-(d + 1)]
        left_den = (grid[d:-1] - grid[:-(d + 1)]).clamp_min(1e-08)
        right_num = grid[d + 1:] - x
        right_den = (grid[d + 1:] - grid[1:-d]).clamp_min(1e-08)
        bases = left_num / left_den * bases[..., :-1] + right_num / right_den * bases[..., 1:]
    return bases

class EdgeKANLayer(nn.Module):

    def __init__(self, in_dim: int, out_dim: int, family: str, n_basis: int, is_first: bool=False) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.family = family
        self.n_basis = n_basis
        self.is_first = is_first
        self.base_weight = nn.Parameter(torch.randn(out_dim, in_dim) * (1.0 / math.sqrt(in_dim)))
        self.coeff = nn.Parameter(torch.randn(out_dim, in_dim, n_basis) * (0.1 / math.sqrt(in_dim * n_basis)))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        if family == 'TrueBSpline':
            k = 3
            n_intervals = max(n_basis - k, 2)
            h = 1.0 / n_intervals
            ext = torch.linspace(-k * h, 1.0 + k * h, n_intervals + 2 * k + 1)
            self.register_buffer('knots', ext)
            assert n_intervals + k == n_basis
        elif family == 'Fourier':
            n_freq = n_basis // 2
            self.register_buffer('freq', torch.arange(1, n_freq + 1, dtype=torch.float32))
            self.has_const_fourier = n_basis % 2 == 1
        else:
            self.register_buffer('mu', torch.linspace(0.0, 1.0, n_basis))
            h = 1.0 / max(n_basis - 1, 1)
            self.h = h

    def _eval_basis(self, x: torch.Tensor) -> torch.Tensor:
        u = x if self.is_first else torch.sigmoid(x)
        if self.family == 'TrueBSpline':
            return bspline_basis(u.clamp(0.0, 1.0), self.knots, k=3)
        if self.family == 'Fourier':
            ang = 2.0 * math.pi * u.unsqueeze(-1) * self.freq
            feats = [torch.cos(ang), torch.sin(ang)]
            if self.has_const_fourier:
                feats.append(torch.ones_like(u.unsqueeze(-1)))
            return torch.cat(feats, dim=-1)
        d = u.unsqueeze(-1) - self.mu
        if self.family in ('RBF', 'BSpline'):
            sigma = max(self.h / math.sqrt(3.0), 0.001) if self.family == 'BSpline' else max(1.5 * self.h, 0.001)
            return torch.exp(-0.5 * (d / sigma) ** 2)
        if self.family == 'Sine':
            sigma = max(1.2 * self.h, 0.001)
            return torch.sin(10.0 * d) * torch.exp(-0.5 * (d / sigma) ** 2)
        if self.family == 'Wavelet':
            sigma = max(1.5 * self.h, 0.001)
            t = d / sigma
            return torch.cos(5.0 * t) * torch.exp(-0.5 * t ** 2)
        if self.family == 'ReLU':
            w = max(2.0 * self.h, 0.001)
            return torch.relu(1.0 - d.abs() / w)
        raise ValueError(self.family)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(F.silu(x), self.base_weight)
        B = self._eval_basis(x)
        edge_out = torch.einsum('nib,oib->no', B, self.coeff)
        return base_out + edge_out + self.bias

class EdgeKAN2Layer(nn.Module):

    def __init__(self, hidden: int, family: str, n_basis: int) -> None:
        super().__init__()
        self.l1 = EdgeKANLayer(1, hidden, family, n_basis, is_first=True)
        self.l2 = EdgeKANLayer(hidden, hidden, family, n_basis, is_first=False)
        self.l3 = EdgeKANLayer(hidden, 1, family, n_basis, is_first=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l3(self.l2(self.l1(x)))

def build_matched_1d_basiskan(name: str, hidden: int, grid: int, seed: int, domain=(0.0, 2 * math.pi)) -> nn.Module:
    set_seed(seed)
    lo, hi = domain
    h = 1.0 / max(grid - 1, 1)
    if name == 'Sine-KAN':
        inner = SineGaussianKAN(hidden, grid, omega=max(10.0, 0.5 / h), sigma=max(1.5 * h, 0.001))
    elif name == 'BSpline-KAN':
        inner = GaussianApproxBSplineKAN(hidden, grid)
    elif name == 'Fourier-KAN':
        inner = FourierKAN(hidden, n_freq=grid // 2)
    elif name == 'Wavelet-KAN':
        inner = MorletWaveletKAN(hidden, grid, sigma=max(1.5 * h, 0.001), omega0=5.0)
    elif name == 'ReLU-KAN':
        inner = ReluKAN(hidden, grid, width=max(2.0 * h, 0.001))
    elif name == 'RBF-KAN':
        inner = GaussianRBFKAN(hidden, grid, sigma=max(1.5 * h, 0.001))
    else:
        raise ValueError(name)
    return _DomainWrapper(inner, lo, hi).to(device())

def build_edge_2l_kan(family: str, hidden: int, n_basis: int, seed: int, domain=(0.0, 2 * math.pi)) -> nn.Module:
    set_seed(seed)
    lo, hi = domain
    return _DomainWrapper(EdgeKAN2Layer(hidden, family, n_basis), lo, hi).to(device())

def fit_backprop_single(builder_fn, x_train: torch.Tensor, y_train: torch.Tensor, x_eval: torch.Tensor, y_eval: torch.Tensor, seed: int, lr: float, epochs: int=300, is_fmri: bool=False) -> tuple[float, float, float, int, float]:
    model = builder_fn(seed)
    n_params = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=ADAM_BETAS, eps=ADAM_EPS)
    sched = CosineAnnealingLR(opt, T_max=max(epochs, 1))
    final_loss = float('inf')
    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(x_train)
        loss = torch.mean((pred - y_train) ** 2)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        sched.step()
        final_loss = float(loss.detach().item())
    model.eval()
    with torch.no_grad():
        pred_eval = model(x_eval).cpu().numpy()
    y_eval_np = y_eval.cpu().numpy()
    if is_fmri:
        m = fmri_metrics(pred_eval, y_eval_np)
        return (m['mse'], m['mae'], m['corr'], n_params, final_loss)
    m = metrics(pred_eval, y_eval_np)
    return (m['mse'], m['mae'], m['r2'], n_params, final_loss)

def fit_backprop_tuned(builder_fn, x_train: torch.Tensor, y_train: torch.Tensor, x_eval: torch.Tensor, y_eval: torch.Tensor, seed: int, epochs: int=300, lr_candidates: tuple[float, ...]=(0.001, 0.003, 0.01, 0.03), is_fmri: bool=False) -> tuple[float, float, float, int, float]:
    best_train_loss = float('inf')
    best_result = None
    best_lr = lr_candidates[0]
    n_params = 0
    for lr in lr_candidates:
        mse, mae, score, n_params, tr_loss = fit_backprop_single(builder_fn, x_train, y_train, x_eval, y_eval, seed, lr, epochs=epochs, is_fmri=is_fmri)
        if math.isfinite(tr_loss) and tr_loss < best_train_loss:
            best_train_loss = tr_loss
            best_lr = lr
            best_result = (mse, mae, score)
    assert best_result is not None
    return (best_result[0], best_result[1], best_result[2], n_params, best_lr)

def fit_backprop_group(builder_fn, data_by_seed: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], epochs: int=300, lr_candidates: tuple[float, ...]=(0.001, 0.003, 0.01, 0.03), is_fmri: bool=False) -> tuple[list[tuple[float, float, float]], int, list[float]]:
    results = []
    lrs = []
    n_params = 0
    for s, xtr, ytr, xev, yev in data_by_seed:
        mse, mae, score, n_params, best_lr = fit_backprop_tuned(builder_fn, xtr, ytr, xev, yev, s, epochs=epochs, lr_candidates=lr_candidates, is_fmri=is_fmri)
        results.append((mse, mae, score))
        lrs.append(best_lr)
    return (results, n_params, lrs)

def main() -> None:
    out_dir = ROOT / 'outputs' / 'revision'
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_syn = []
    rows_fmri = []
    print('=== Part A: Synthetic T6-T8 Backprop + Parameter-Matched KAN Baselines ===', flush=True)
    sota_names = ('Sine-KAN', 'BSpline-KAN', 'Fourier-KAN', 'Wavelet-KAN', 'ReLU-KAN')
    edge_families = ('Sine', 'BSpline', 'TrueBSpline', 'Fourier', 'Wavelet', 'ReLU', 'RBF')
    for tname, fn in SOTA_COMPARISON.items():
        print(f'  [Part A] target={tname} ...', flush=True)
        syn_data = []
        for seed in SEEDS_SHORT:
            d = make_data(fn, seed)
            syn_data.append((seed, d.x_train, d.y_train, d.x_test, d.y_test))
        for epochs in (60, 100):
            for mlabel, r, frac in (('A-HKAN-r2', 2, False), ('A-HKAN-r3', 3, False), ('AF-HKAN-r2', 2, True), ('AF-HKAN-r3', 3, True)):
                mses, maes, r2s = ([], [], [])
                n_p = 0
                for seed in SEEDS_SHORT:
                    fit = train_ahkan(fn, seed, max_order=r, adaptive_order=False, epochs=epochs, kernel_kind='laplacian', fractional_hilbert=frac)
                    n_p = count_params(fit.model)
                    mses.append(fit.test_metrics['mse'])
                    maes.append(fit.test_metrics['mae'])
                    r2s.append(fit.test_metrics['r2'])
                rows_syn.append({'target': tname, 'group': f'Proposed_{epochs}ep', 'model': mlabel, 'params': n_p, 'epochs': epochs, 'mse_mean': float(np.mean(mses)), 'mse_std': float(np.std(mses)), 'mae_mean': float(np.mean(maes)), 'r2_mean': float(np.mean(r2s))})
        for name in sota_names + ('KAN',):
            res_list, n_p, best_lr = fit_backprop_group(lambda s, _n=name: build_sota(_n, s), syn_data, epochs=300)
            label = 'RBF-KAN(orig)' if name == 'KAN' else f'{name}(orig)'
            rows_syn.append({'target': tname, 'group': 'Backprop_OrigSize_300ep', 'model': label, 'params': n_p, 'epochs': 300, 'mse_mean': float(np.mean([x[0] for x in res_list])), 'mse_std': float(np.std([x[0] for x in res_list])), 'mae_mean': float(np.mean([x[1] for x in res_list])), 'r2_mean': float(np.mean([x[2] for x in res_list]))})
        for name in sota_names + ('RBF-KAN',):
            res_list, n_p, best_lr = fit_backprop_group(lambda s, _n=name: build_matched_1d_basiskan(_n, hidden=40, grid=80, seed=s), syn_data, epochs=300)
            rows_syn.append({'target': tname, 'group': 'Backprop_Matched1L_300ep', 'model': f'{name}(1L-matched)', 'params': n_p, 'epochs': 300, 'mse_mean': float(np.mean([x[0] for x in res_list])), 'mse_std': float(np.std([x[0] for x in res_list])), 'mae_mean': float(np.mean([x[1] for x in res_list])), 'r2_mean': float(np.mean([x[2] for x in res_list]))})
        for fam in edge_families:
            res_list, n_p, best_lr = fit_backprop_group(lambda s, _f=fam: build_edge_2l_kan(_f, hidden=16, n_basis=10, seed=s), syn_data, epochs=300)
            rows_syn.append({'target': tname, 'group': 'Backprop_Matched2L_300ep', 'model': f'{fam}-KAN(2L-matched)', 'params': n_p, 'epochs': 300, 'mse_mean': float(np.mean([x[0] for x in res_list])), 'mse_std': float(np.std([x[0] for x in res_list])), 'mae_mean': float(np.mean([x[1] for x in res_list])), 'r2_mean': float(np.mean([x[2] for x in res_list]))})
    csv_syn = out_dir / 'rev05_kan_baselines_synthetic.csv'
    with csv_syn.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_syn[0].keys()))
        w.writeheader()
        w.writerows(rows_syn)
    print(f'Saved Part A to {csv_syn}', flush=True)
    print('\n=== Part B: fMRI ROI 24/52/12 Parameter-Matched Backprop KAN Baselines ===', flush=True)
    bundle = load_for_fig8()
    for roi in ROIS_RECONSTRUCTION:
        print(f'  [Part B] ROI {roi} ...', flush=True)
        y = bundle[roi].bold
        xt, yt = _tensors(y)
        fmri_data = [(seed, xt, yt, xt, yt) for seed in SEEDS_FMRI]
        for hidden in (8, 24):
            for mlabel, r, frac in (('A-HKAN-r2', 2, False), ('A-HKAN-r3', 3, False), ('AF-HKAN-r2', 2, True), ('AF-HKAN-r3', 3, True)):
                mses, corrs = ([], [])
                n_p = 0
                for seed in SEEDS_FMRI:
                    fit = train_ahkan_series(y, seed, max_order=r, hidden=hidden, epochs=FMRI_EPOCHS_RECON, fractional_hilbert=frac)
                    n_p = count_params(fit.model)
                    mses.append(fit.metrics['mse'])
                    corrs.append(fit.metrics['corr'])
                rows_fmri.append({'roi': f'ROI_{roi}', 'budget': f'd={hidden}', 'model': f'{mlabel}(d={hidden})', 'params': n_p, 'mse_mean': float(np.mean(mses)), 'mse_std': float(np.std(mses)), 'corr_mean': float(np.mean(corrs))})
        budgets = [('Match_d8(~5.8k)', 48, 120, 20, 12), ('Match_d24(~44k)', 196, 224, 50, 16)]
        for bname, h1, g1, h2, b2 in budgets:
            for name in sota_names + ('RBF-KAN',):
                res_list, n_p, _ = fit_backprop_group(lambda s, _n=name, _h=h1, _g=g1: build_matched_1d_basiskan(_n, hidden=_h, grid=_g, seed=s, domain=(0.0, 1.0)), fmri_data, epochs=300, is_fmri=True)
                rows_fmri.append({'roi': f'ROI_{roi}', 'budget': bname, 'model': f'{name}(1L-matched)', 'params': n_p, 'mse_mean': float(np.mean([x[0] for x in res_list])), 'mse_std': float(np.std([x[0] for x in res_list])), 'corr_mean': float(np.mean([x[2] for x in res_list]))})
            for fam in ('TrueBSpline', 'Fourier', 'Wavelet', 'ReLU', 'Sine'):
                res_list, n_p, _ = fit_backprop_group(lambda s, _f=fam, _h=h2, _b=b2: build_edge_2l_kan(_f, hidden=_h, n_basis=_b, seed=s, domain=(0.0, 1.0)), fmri_data, epochs=300, is_fmri=True)
                rows_fmri.append({'roi': f'ROI_{roi}', 'budget': bname, 'model': f'{fam}-KAN(2L-matched)', 'params': n_p, 'mse_mean': float(np.mean([x[0] for x in res_list])), 'mse_std': float(np.std([x[0] for x in res_list])), 'corr_mean': float(np.mean([x[2] for x in res_list]))})
    csv_fmri = out_dir / 'rev05_kan_baselines_fmri.csv'
    with csv_fmri.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_fmri[0].keys()))
        w.writeheader()
        w.writerows(rows_fmri)
    print('\n--- Synthetic Summary ---', flush=True)
    for r in rows_syn:
        print(f"{r['target']:20s} | {r['group']:24s} | {r['model']:22s} (P={r['params']:4d}) | MSE={r['mse_mean']:.4f}±{r['mse_std']:.4f} | R2={r['r2_mean']:.4f}")
    print('\n--- fMRI Summary ---', flush=True)
    for r in rows_fmri:
        print(f"{r['roi']:6s} | {r['budget']:16s} | {r['model']:24s} (P={r['params']:5d}) | MSE={r['mse_mean']:.4f}±{r['mse_std']:.4f} | corr={r['corr_mean']:.4f}")
    print(f'Saved to {csv_syn} and {csv_fmri}')
if __name__ == '__main__':
    main()
