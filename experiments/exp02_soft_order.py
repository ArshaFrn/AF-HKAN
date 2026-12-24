from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from configs.common import BETA, OUTPUT_FIG, device
from data.synthetic_functions import f_complex, f_sharp, f_smooth
from experiments.common.train_utils import make_data, train_ahkan
from experiments.common.plotting_style import MODEL_COLOR, ORDER_STYLE, TRAIN_POINTS, TRUE_LINE, apply_style, panel_label, savefig, shade_critical

def gate_curves(alpha: np.ndarray, r_max: int=4, beta: float=BETA):
    a = torch.tensor(alpha, dtype=torch.float32)
    degrees = torch.arange(r_max + 1, dtype=torch.float32)
    w = torch.sigmoid(beta * (F.softplus(a)[:, None] - degrees[None, :]))
    rbar = w.sum(dim=-1) - 1.0
    return (w.numpy(), rbar.numpy(), F.softplus(a).numpy())

def _concat_snapshot(snapshots):
    alphas, rbars, mus = ([], [], [])
    for snap in snapshots:
        a = snap['alpha'].numpy().reshape(-1)
        r = snap['r_bar'].numpy().reshape(-1)
        mu = snap['mu'].numpy()
        n_ch = a.size // mu.size
        mu_rep = np.tile(mu, n_ch)
        alphas.append(a)
        rbars.append(r)
        mus.append(mu_rep)
    return (np.concatenate(alphas), np.concatenate(rbars), np.concatenate(mus))

def run() -> Path:
    apply_style()
    print(f'[fig2] device={device()}')
    print('[fig2] training soft-order A-HKAN and AF-HKAN on smooth / sharp / heterogeneous ...')
    smooth = train_ahkan(f_smooth, seed=42, max_order=5, adaptive_order=True, record_order=True)
    sharp = train_ahkan(f_sharp, seed=42, max_order=5, adaptive_order=True, record_order=True)
    hetero = train_ahkan(f_complex, seed=42, max_order=5, adaptive_order=True, record_order=True)
    sharp_af = train_ahkan(f_sharp, seed=42, max_order=5, adaptive_order=True, record_order=True, fractional_hilbert=True)
    print('[fig2] training fixed-order A-HKAN r=1,2,3 on heterogeneous ...')
    fixed = {r: train_ahkan(f_sharp, seed=42, max_order=r, adaptive_order=False, record_order=False) for r in (1, 2, 3)}
    alpha_grid = np.linspace(-4.0, 10.0, 400)
    W, rbar_a, sp = gate_curves(alpha_grid)
    a_s, r_s, mu_s = _concat_snapshot(smooth.snapshots)
    a_h, r_h, mu_h = _concat_snapshot(sharp.snapshots)
    data_sharp = make_data(f_sharp, seed=42)
    x_plot = data_sharp.x_plot.cpu().numpy()
    y_true = data_sharp.y_plot.cpu().numpy()
    x_train = data_sharp.x_train.cpu().numpy()
    y_train = data_sharp.y_train.cpu().numpy()
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.0))
    fig.subplots_adjust(wspace=0.3, hspace=0.42, top=0.9, bottom=0.14)
    ax = axes[0, 0]
    colors = ['#4c78a8', '#f58518', '#54a24b', '#e45756', '#b279a2']
    for m in range(W.shape[1]):
        ax.plot(alpha_grid, W[:, m], color=colors[m], lw=2.0, label=f'$W_{m}$')
    trained_alpha = np.concatenate([a_s, a_h])
    ax.axvspan(trained_alpha.min(), trained_alpha.max(), color='0.85', alpha=0.7, zorder=0)
    ax.set_xlabel('order parameter $\\alpha$')
    ax.set_ylabel('gate weight $W_m(\\alpha)$')
    ax.set_title('Soft-order gates')
    ax.legend(ncol=2, loc='center right', fontsize=8)
    ax.set_ylim(-0.05, 1.05)
    panel_label(ax, 'a')
    ax = axes[0, 1]
    ax.plot(alpha_grid, rbar_a, color='crimson', lw=2.2, label='$\\bar{r}(\\alpha)$')
    ax.plot(alpha_grid, sp, color='0.35', ls='--', lw=1.6, label='softplus$(\\alpha)$')
    ax.set_xlabel('order parameter $\\alpha$')
    ax.set_ylabel('value')
    ax.set_title('Continuous effective order')
    ax.legend(loc='upper left', fontsize=8)
    ax.text(0.55, 0.18, '$\\partial\\bar{r}/\\partial\\alpha>0$', transform=ax.transAxes, fontsize=9)
    panel_label(ax, 'b')
    ax = axes[0, 2]
    ax.scatter(a_h, r_h, c='crimson', s=22, alpha=0.45, marker='^', label='heterogeneous', zorder=2)
    ax.scatter(a_s, r_s, facecolors='none', edgecolors='k', s=22, linewidths=0.7, marker='o', label='smooth', zorder=3)
    ax.set_xlabel('learned $\\alpha_{c,k}$')
    ax.set_ylabel('effective order $\\bar{r}_{c,k}$')
    ax.set_title('Learned order vs. $\\alpha$')
    ax.legend(loc='lower right', fontsize=8)
    panel_label(ax, 'c')
    ax = axes[1, 0]
    ax.plot(x_plot, smooth.spatial_rbar, color='k', lw=2.0, label='smooth')
    ax.plot(x_plot, sharp.spatial_rbar, color='crimson', lw=2.0, label='heterogeneous')
    shade_critical(ax, 2.5, 3.5)
    ax.axvline(3.0, color='0.4', ls='--', lw=1.0)
    ax.set_xlabel('$x$')
    ax.set_ylabel('local $\\bar{r}(x)$')
    ax.set_title('Spatial order map')
    ax.legend(loc='upper left', fontsize=8)
    panel_label(ax, 'd')
    ax = axes[1, 1]
    ax.plot(smooth.history_rbar, color=MODEL_COLOR['smooth'], lw=2.0, label='smooth')
    ax.plot(sharp.history_rbar, color=MODEL_COLOR['sharp'], lw=2.0, label='sharp transition')
    ax.plot(hetero.history_rbar, color=MODEL_COLOR['heterogeneous'], lw=2.0, label='heterogeneous')
    ax.set_xlabel('epoch')
    ax.set_ylabel('mean $\\bar{r}$')
    ax.set_title('Order trajectory')
    ax.legend(loc='upper right', fontsize=8)
    panel_label(ax, 'e')
    ax = axes[1, 2]
    ax.scatter(x_train, y_train, **TRAIN_POINTS, label='train')
    ax.plot(x_plot, y_true, **TRUE_LINE, label='true')
    shade_critical(ax, 2.5, 3.5)
    for r, res in fixed.items():
        ax.plot(x_plot, res.y_plot, **ORDER_STYLE[r])
    ax.plot(x_plot, sharp.y_plot, color='crimson', lw=2.2, label='A-HKAN soft-order')
    ax.plot(x_plot, sharp_af.y_plot, color='#1f77b4', lw=2.0, ls='--', label='AF-HKAN soft-order')
    ax.set_xlabel('$x$')
    ax.set_ylabel('$f(x)$')
    mses = {'soft': sharp.test_metrics['mse'], 'AF': sharp_af.test_metrics['mse']}
    mses.update({f'r={r}': fixed[r].test_metrics['mse'] for r in fixed})
    txt = '  '.join((f'{k}={v:.3f}' for k, v in mses.items()))
    ax.set_title('Soft-order vs. fixed $r$\n' + 'test MSE: ' + txt, fontsize=10)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=7.5, frameon=False)
    panel_label(ax, 'f')
    fig.suptitle('A-HKAN — differentiable adaptive complexity allocation', fontsize=13, y=0.98)
    out = OUTPUT_FIG / 'fig2.png'
    savefig(fig, out)
    plt.close(fig)
    print('[fig2] test MSE (sharp / heterogeneous target):')
    print(f"  soft-order : {sharp.test_metrics['mse']:.4f}")
    print(f"  AF-HKAN    : {sharp_af.test_metrics['mse']:.4f}")
    for r in (1, 2, 3):
        print(f"  fixed r={r}: {fixed[r].test_metrics['mse']:.4f}")
    return out
if __name__ == '__main__':
    run()
