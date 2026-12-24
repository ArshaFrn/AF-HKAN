from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from afhkan.layers.kernel import KERNEL_KINDS
from configs.common import EPOCHS_SHORT, KERNEL_SIGMA, OUTPUT_FIG, SEEDS_SHORT, device
from data.synthetic_functions import KERNEL_COMPARISON
from experiments.common.train_utils import train_ahkan
from experiments.common.plotting_style import MODEL_COLOR, apply_style, panel_label, savefig

def run() -> Path:
    apply_style()
    kernels = list(KERNEL_KINDS)
    scenarios = list(KERNEL_COMPARISON.keys())
    n_runs = len(scenarios) * len(kernels) * len(SEEDS_SHORT)
    print(f'[fig5] device={device()}  kernels={kernels}  runs={n_runs}')
    mse = {s: {k: [] for k in kernels} for s in scenarios}
    mae = {s: {k: [] for k in kernels} for s in scenarios}
    r2 = {s: {k: [] for k in kernels} for s in scenarios}
    loss_hist = {k: [] for k in kernels}
    mse_af = {s: {k: [] for k in kernels} for s in scenarios}
    for s_name, fn in KERNEL_COMPARISON.items():
        for kind in kernels:
            for seed in SEEDS_SHORT:
                print(f'[fig5] {s_name:18s}  {kind:10s}  A-HKAN  seed={seed}')
                fit = train_ahkan(fn, seed, max_order=2, adaptive_order=False, epochs=EPOCHS_SHORT, kernel_kind=kind, sigma_init=KERNEL_SIGMA[kind])
                mse[s_name][kind].append(fit.test_metrics['mse'])
                mae[s_name][kind].append(fit.test_metrics['mae'])
                r2[s_name][kind].append(fit.test_metrics['r2'])
                loss_hist[kind].append(np.asarray(fit.history_loss, dtype=float))
                print(f'[fig5] {s_name:18s}  {kind:10s}  AF-HKAN  seed={seed}')
                fit_af = train_ahkan(fn, seed, max_order=2, adaptive_order=False, epochs=EPOCHS_SHORT, kernel_kind=kind, sigma_init=KERNEL_SIGMA[kind], fractional_hilbert=True)
                mse_af[s_name][kind].append(fit_af.test_metrics['mse'])
    mse_mean = np.array([[float(np.mean(mse[s][k])) for k in kernels] for s in scenarios])
    mse_af_mean = np.array([[float(np.mean(mse_af[s][k])) for k in kernels] for s in scenarios])
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 9.2))
    fig.subplots_adjust(wspace=0.32, hspace=0.38)
    ax = axes[0, 0]
    sns.heatmap(np.vstack([mse_mean, mse_af_mean]), ax=ax, annot=True, fmt='.3f', cmap='YlOrRd', xticklabels=[k.capitalize() for k in kernels], yticklabels=list(scenarios) + [f'{s} AF' for s in scenarios], cbar_kws={'label': 'test MSE'})
    ax.set_title('MSE heatmap')
    panel_label(ax, 'a', x=-0.08, y=1.08)
    ax = axes[0, 1]
    sharp = scenarios[0]
    mse_s = np.array([float(np.mean(mse[sharp][k])) for k in kernels])
    mae_s = np.array([float(np.mean(mae[sharp][k])) for k in kernels])
    r2_s = np.array([max(float(np.mean(r2[sharp][k])), 0.0) for k in kernels])

    def _invert(vals: np.ndarray) -> np.ndarray:
        lo, hi = (float(vals.min()), float(vals.max()))
        if hi - lo < 1e-12:
            return np.ones_like(vals)
        return (hi - vals) / (hi - lo)
    scores = np.stack([_invert(mse_s), _invert(mae_s), r2_s], axis=1)
    r2_lo, r2_hi = (float(r2_s.min()), float(r2_s.max()))
    if r2_hi - r2_lo > 1e-12:
        scores[:, 2] = (r2_s - r2_lo) / (r2_hi - r2_lo)
    labels = ['Inv. MSE', 'Inv. MAE', '$R^2$']
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    angles = np.concatenate([angles, angles[:1]])
    ax.remove()
    ax = fig.add_subplot(2, 2, 2, polar=True)
    for i, kind in enumerate(kernels):
        vals = np.concatenate([scores[i], scores[i, :1]])
        ax.plot(angles, vals, color=MODEL_COLOR[kind], lw=2.0, label=kind.capitalize())
        ax.fill(angles, vals, color=MODEL_COLOR[kind], alpha=0.1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_title('Sharp transition — radar', pad=16)
    ax.legend(loc='upper right', bbox_to_anchor=(1.28, 1.12), fontsize=8, frameon=False)
    panel_label(ax, 'b', x=0.0, y=1.12)
    ax = axes[1, 0]
    epochs = np.arange(1, EPOCHS_SHORT + 1)
    tails = []
    for kind in kernels:
        arr = np.stack(loss_hist[kind], axis=0)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        ax.plot(epochs, mean, color=MODEL_COLOR[kind], lw=2.0, label=kind.capitalize())
        ax.fill_between(epochs, mean - std, mean + std, color=MODEL_COLOR[kind], alpha=0.08)
        tails.append(mean)
    ax.set_xlim(18, EPOCHS_SHORT)
    settled = np.concatenate([c[17:] for c in tails])
    ax.set_ylim(0.0, max(float(np.max(settled)) * 1.18, 0.05))
    ax.set_xlabel('epoch')
    ax.set_ylabel('train loss')
    ax.set_title('Loss convergence (zoomed)')
    ax.legend(loc='upper right')
    panel_label(ax, 'c')
    ax = axes[1, 1]
    violin_data, violin_labels, violin_colors = ([], [], [])
    for kind in kernels:
        vals = np.concatenate([np.asarray(mse[s][kind]) for s in scenarios])
        violin_data.append(vals)
        violin_labels.append(kind.capitalize())
        violin_colors.append(MODEL_COLOR[kind])
    parts = ax.violinplot(violin_data, showmeans=True, showextrema=True)
    for body, color in zip(parts['bodies'], violin_colors):
        body.set_facecolor(color)
        body.set_alpha(0.7)
        body.set_edgecolor('k')
    ax.set_xticks(np.arange(1, len(kernels) + 1))
    ax.set_xticklabels(violin_labels)
    ax.set_ylabel('test MSE (all scenarios)')
    ax.set_title('MSE distribution')
    panel_label(ax, 'd')
    print('\n[fig5] mean test MSE')
    for i, s in enumerate(scenarios):
        best_k = kernels[int(np.argmin(mse_mean[i]))]
        for j, k in enumerate(kernels):
            mark = ' *' if k == best_k else ''
            print(f'  {s:18s}  {k:10s}  A-HKAN {mse_mean[i, j]:.4f}{mark}  AF-HKAN {mse_af_mean[i, j]:.4f}')
    fig.suptitle('A-HKAN — kernel function comparison', fontsize=13, y=1.02)
    out = OUTPUT_FIG / 'fig5.png'
    savefig(fig, out)
    plt.close(fig)
    return out
if __name__ == '__main__':
    run()
