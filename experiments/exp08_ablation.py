from __future__ import annotations
import csv
import sys
from copy import deepcopy
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from afhkan.models.regressor import AHKAN2DRegressor, AHKANRegressor
from configs.common import BETA, D_HIDDEN, DOMAIN, DOMAIN_2D, EPOCHS, G, GRAD_CLIP, KERNEL, LAMBDA_ORDER, LAMBDA_REG, LAMBDA_SMOOTH, MODES, NUM_LAYERS, OUTPUT_FIG, OUTPUT_TAB, SEEDS_SHORT, device
from data.synthetic_functions import FUNCTIONS_2D, f_burst, f_complex, f_high, f_hybrid, f_poly, f_sharp_heaviside, f_smooth
from experiments.common.train_utils import _fit_ahkan, _optimizer, make_data, make_data_2d, metrics, set_seed
from experiments.common.plotting_style import apply_style, gold_star, savefig
_WIDE = dict(sigma_init=1.0, top_j=G, learnable_kernel_bandwidth=False)
_LOCAL = dict(sigma_init=0.1, top_j=4, learnable_kernel_bandwidth=False)
_FULL = dict(sigma_init=0.1, top_j=G, learnable_kernel_bandwidth=False, adaptive_order=False, use_pou_normalization=True, max_order=2)
CONFIGS = (('B0', 'HNO (GELU)', dict(activation='gelu', adaptive_order=False, max_order=3, **_WIDE)), ('B1', 'Fixed-order, wide kernel', dict(adaptive_order=False, learnable_coefficients=True, max_order=3, **_WIDE)), ('B2', 'Frozen coefficients', dict(adaptive_order=False, learnable_coefficients=False, max_order=3, **_WIDE)), ('B3', 'Adaptive order, wide kernel', dict(adaptive_order=True, learnable_coefficients=True, max_order=3, **_WIDE)), ('B4', 'Localized, top-4 only', dict(adaptive_order=True, use_pou_normalization=True, max_order=3, **_LOCAL)), ('B5', 'No PoU', dict(adaptive_order=True, use_pou_normalization=False, max_order=3, **_LOCAL)), ('B6', 'Full A-HKAN-r2', dict(**_FULL)), ('AF', 'AF-HKAN', dict(**_FULL, fractional_hilbert=True)))
TARGETS_1D = (('Smooth Sinusoidal', f_smooth), ('Discontinuous Step', f_sharp_heaviside), ('High Frequency', f_high), ('Polynomial', f_poly), ('Complex Mixed', f_complex), ('Sharp-Smooth Hybrid', f_hybrid), ('Localized Burst', f_burst))

def _build_1d(seed: int, **flags) -> AHKANRegressor:
    set_seed(seed)
    max_order = int(flags.pop('max_order', 3))
    return AHKANRegressor(hidden_channels=D_HIDDEN, num_layers=NUM_LAYERS, modes=MODES, grid_size=G, max_order=max_order, kernel_kind=KERNEL, beta=BETA, domain_min=DOMAIN[0], domain_max=DOMAIN[1], **flags).to(device())

def _fit_1d(fn, seed: int, flags: dict) -> float:
    data = make_data(fn, seed)
    fit = _fit_ahkan(_build_1d(seed, **deepcopy(flags)), data, epochs=100)
    return float(fit.test_metrics['mse'])

def _fit_2d(fn, seed: int, flags: dict, epochs: int=EPOCHS) -> float:
    x1, x2, y_train, y_true, _ = make_data_2d(fn, seed)
    set_seed(seed)
    cfg = deepcopy(flags)
    max_order = int(cfg.pop('max_order', 3))
    model = AHKAN2DRegressor(hidden_channels=D_HIDDEN, num_layers=NUM_LAYERS, modes=MODES, grid_size=G, max_order=max_order, kernel_kind=KERNEL, beta=BETA, domain_min=DOMAIN_2D[0], domain_max=DOMAIN_2D[1], **cfg).to(device())
    opt = _optimizer(model)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(x1, x2)
        mse = torch.mean((pred - y_train) ** 2)
        loss = mse + LAMBDA_REG * model.regularization_loss(LAMBDA_ORDER, LAMBDA_SMOOTH)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        if all((p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())):
            opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        y_hat = model(x1, x2)
    return metrics(y_hat.detach().cpu().numpy(), y_true.detach().cpu().numpy())['mse']

def _rank(means: list[float]) -> list[int]:
    order = np.argsort(means)
    rank = np.empty(len(means), dtype=int)
    rank[order] = np.arange(1, len(means) + 1)
    return rank.tolist()

def _run_scenario(kind: str, name: str, fn) -> dict:
    print(f'[ablation] {kind} {name}  device={device()}  seeds={SEEDS_SHORT}')
    rows = []
    for key, label, flags in CONFIGS:
        mses = []
        for seed in SEEDS_SHORT:
            print(f'[ablation] {name}  {key} {label}  seed={seed}')
            mse = _fit_1d(fn, seed, flags) if kind == '1D' else _fit_2d(fn, seed, flags)
            mses.append(mse)
            print(f'    mse={mse:.4f}')
        rows.append((key, label, np.array(mses, dtype=float)))
    return {'title': f'{kind}: {name}', 'kind': kind, 'rows': rows}

def run() -> tuple[Path, Path]:
    apply_style()
    panels = [(name, _run_scenario('1D', name, fn)) for name, fn in TARGETS_1D]
    panels += [(name, _run_scenario('2D', name, fn)) for name, fn in FUNCTIONS_2D.items()]
    OUTPUT_TAB.mkdir(parents=True, exist_ok=True)
    tab_path = OUTPUT_TAB / 'table_ablation.csv'
    with tab_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Kind', 'Scenario', 'ID', 'Configuration', 'MSE_mean', 'MSE_std', 'Rank'])
        for scen, panel in panels:
            means = [float(arr.mean()) for _, _, arr in panel['rows']]
            stds = [float(arr.std()) for _, _, arr in panel['rows']]
            ranks = _rank(means)
            for (key, label, _arr), mean, std, rk in zip(panel['rows'], means, stds, ranks):
                star = '*' if rk == 1 else ''
                writer.writerow([panel['kind'], scen, key, label, f'{mean:.4f}', f'{std:.4f}', f'{rk}{star}'])
                print(f"  {panel['kind']:2s}  {scen:22s}  {key:4s} {label:28s}  MSE {mean:.4f}+/-{std:.4f}  rank {rk}{star}")
    fig_path = OUTPUT_FIG / 'fig_ablation.png'
    _save_figure(panels, fig_path)
    return (fig_path, tab_path)

def _bar_colors(keys: list[str]) -> list[str]:
    return ['#9467bd' if key == 'B6' else '#1f77b4' if key == 'AF' else '#b0b0b0' for key in keys]

def _save_figure(panels, fig_path: Path) -> None:
    n = len(panels)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14.8, 3.15 * nrows), squeeze=False)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.9, bottom=0.1, wspace=0.32, hspace=0.48)
    axes_flat = axes.ravel()
    for i, ax in enumerate(axes_flat):
        if i >= n:
            ax.set_visible(False)
            continue
        _scen, panel = panels[i]
        keys = [key for key, _, _ in panel['rows']]
        means = np.array([float(arr.mean()) for _, _, arr in panel['rows']])
        stds = np.array([float(arr.std()) for _, _, arr in panel['rows']])
        x = np.arange(len(keys))
        ax.bar(x, means, yerr=stds, color=_bar_colors(keys), capsize=2.0, edgecolor='k', linewidth=0.35, error_kw={'linewidth': 0.5}, zorder=3)
        best = int(np.argmin(means))
        gold_star(ax, best, float(means[best] + stds[best]))
        ax.set_xticks(x)
        ax.set_xticklabels(keys, fontsize=8)
        ax.set_title(panel['title'], fontsize=10)
        ax.set_yscale('log')
        if i % ncols == 0:
            ax.set_ylabel('test MSE')
        ax.yaxis.grid(True, linestyle='--', linewidth=0.4, alpha=0.6)
        ax.set_axisbelow(True)
    fig.suptitle('Ablation on 1D and 2D regressions: A-HKAN (purple), AF-HKAN (blue), stripped variants (gray)', fontsize=11, y=0.98)
    savefig(fig, fig_path)
    plt.close(fig)
if __name__ == '__main__':
    run()
