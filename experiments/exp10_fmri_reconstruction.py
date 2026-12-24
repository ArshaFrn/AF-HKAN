from __future__ import annotations
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
from configs.common import FMRI_D_HIDDEN, FMRI_D_HIDDEN_SOTA, FMRI_EPOCHS_RECON, FMRI_EPOCHS_SOTA, FMRI_G, OUTPUT_FIG, OUTPUT_TAB, SEEDS_FMRI, device
from data.fmri_common import ROIS_RECONSTRUCTION
from data.fmri_loader_single_subject import load_for_fig8
from data.fmri_parcels import lag1_ac
from experiments.common.fmri_utils import AFHKAN_FMRI_MODELS, AHKAN_FMRI_MODELS, FMRI_SOTA, time_sec, train_named
from experiments.common.plotting_style import FMRI_BOLD, MODEL_COLOR, apply_style, figure_legend, gold_star, paper_grid, savefig
ALL_MODELS = AHKAN_FMRI_MODELS + AFHKAN_FMRI_MODELS + FMRI_SOTA
TOP_OVERLAY = ('A-HKAN-r2', 'AF-HKAN-r2', 'A-HKAN-r3', 'ReLU-KAN', 'Sine-KAN')

def run() -> tuple[Path, Path]:
    apply_style()
    bundle = load_for_fig8()
    rois = list(ROIS_RECONSTRUCTION)
    print(f'[fig8] device={device()}  ROIs={rois}  models={list(ALL_MODELS)}')
    store = {roi: {m: [] for m in ALL_MODELS} for roi in rois}
    overlay = {roi: {} for roi in rois}
    for roi in rois:
        y = bundle[roi].bold
        print(f'[fig8] ROI {roi}  AC={lag1_ac(y):.3f}  T={len(y)}')
        for name in ALL_MODELS:
            for seed in SEEDS_FMRI:
                print(f'  {name:12s}  seed={seed}')
                fit = train_named(name, y, seed, epochs=FMRI_EPOCHS_RECON)
                print(f"  {name:12s}  seed={seed}  mse={fit.metrics['mse']:.4f}  corr={fit.metrics['corr']:.3f}")
                store[roi][name].append(fit.metrics)
                if seed == SEEDS_FMRI[0]:
                    overlay[roi][name] = fit
    t = time_sec(len(bundle[rois[0]].bold))
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.6))
    fig.subplots_adjust(wspace=0.28, hspace=0.4, top=0.88, bottom=0.14)
    overlay_handles = None
    for col, roi in enumerate(rois):
        ax = axes[0, col]
        y = bundle[roi].bold
        ax.plot(t, y, **FMRI_BOLD)
        for name in TOP_OVERLAY:
            ax.plot(t, overlay[roi][name].y_hat, color=MODEL_COLOR[name], lw=2.15 if name.startswith(('A-HKAN', 'AF-HKAN')) else 1.35, label=name, zorder=5 if name.startswith(('A-HKAN', 'AF-HKAN')) else 3)
        means = {m: float(np.mean([x['mse'] for x in store[roi][m]])) for m in ALL_MODELS}
        corrs = {m: float(np.mean([x['corr'] for x in store[roi][m]])) for m in ALL_MODELS}
        best = min(means, key=means.get)
        ax.set_title(f'ROI {roi}\nBest: {best}  MSE={means[best]:.4f}  Corr={corrs[best]:.3f}', fontsize=10)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Z-scored BOLD')
        ax.set_xlim(0, t[-1])
        ax.set_ylim(-3.2, 3.2)
        paper_grid(ax)
        if overlay_handles is None:
            overlay_handles, overlay_labels = ax.get_legend_handles_labels()
    metric_keys = (('mse', 'MSE', 'Reconstruction MSE (log)', True), ('r2', '$R^2$', '$R^2$', False), ('corr', 'Correlation', 'Pearson r', False))
    n_roi = len(rois)
    n_mod = len(ALL_MODELS)
    width = 0.11
    x0 = np.arange(n_roi)
    for col, (key, title, ylabel, log_y) in enumerate(metric_keys):
        ax = axes[1, col]
        for mi, name in enumerate(ALL_MODELS):
            vals = np.array([np.mean([m[key] for m in store[roi][name]]) for roi in rois])
            sds = np.array([np.std([m[key] for m in store[roi][name]]) for roi in rois])
            xpos = x0 + (mi - (n_mod - 1) / 2.0) * width
            ax.bar(xpos, vals, width * 0.92, yerr=sds, color=MODEL_COLOR[name], edgecolor='k', linewidth=0.35, capsize=2.0, label=name, zorder=3)
            for ri, roi in enumerate(rois):
                group = {m: float(np.mean([x[key] for x in store[roi][m]])) for m in ALL_MODELS}
                if key == 'mse':
                    best_m = min(group, key=group.get)
                else:
                    best_m = max(group, key=group.get)
                if name == best_m:
                    gold_star(ax, float(xpos[ri]), float(vals[ri] + sds[ri]))
        ax.set_xticks(x0)
        ax.set_xticklabels([f'ROI {r}' for r in rois])
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
        if log_y:
            ax.set_yscale('log')
            ax.set_ylim(0.001, 2.0)
        elif key == 'mse':
            ax.set_ylim(0.0, 1.05)
        elif key == 'r2':
            ax.set_ylim(0.0, 1.08)
        else:
            ax.set_ylim(0.0, 1.08)
        paper_grid(ax)
    bar_handles, bar_labels = axes[1, 0].get_legend_handles_labels()
    figure_legend(fig, overlay_handles[:1] + bar_handles, overlay_labels[:1] + bar_labels, ncol=5, y=0.06, fontsize=8)
    fig.suptitle(f'fMRI KAN Architecture Comparison — A-HKAN\nA-HKAN: hd={FMRI_D_HIDDEN}, G={FMRI_G}, PoU+Laplacian | Others: hd={FMRI_D_HIDDEN_SOTA}, G={FMRI_G} | A-HKAN {FMRI_EPOCHS_RECON} ep dual-LR / SOTA {FMRI_EPOCHS_SOTA} ep Adam | Full-series fit | n={len(SEEDS_FMRI)} seeds', fontsize=11, fontweight='bold', y=0.98)
    fig_path = OUTPUT_FIG / 'fig8.png'
    savefig(fig, fig_path)
    plt.close(fig)
    OUTPUT_TAB.mkdir(parents=True, exist_ok=True)
    tab_path = OUTPUT_TAB / 'table3.csv'
    fieldnames = ['Model']
    for roi in rois:
        fieldnames += [f'ROI{roi}_MSE_mean', f'ROI{roi}_MSE_std', f'ROI{roi}_Corr_mean', f'ROI{roi}_Corr_std']
    rows = []
    print('\nTable 3')
    for name in ALL_MODELS:
        row = {'Model': name}
        bits = [f'{name:12s}']
        for roi in rois:
            mse_a = np.array([m['mse'] for m in store[roi][name]])
            cr_a = np.array([m['corr'] for m in store[roi][name]])
            row[f'ROI{roi}_MSE_mean'] = f'{mse_a.mean():.4f}'
            row[f'ROI{roi}_MSE_std'] = f'{mse_a.std():.4f}'
            row[f'ROI{roi}_Corr_mean'] = f'{cr_a.mean():.4f}'
            row[f'ROI{roi}_Corr_std'] = f'{cr_a.std():.4f}'
            bits.append(f'ROI{roi} MSE {mse_a.mean():.3f}+/-{mse_a.std():.3f}  r {cr_a.mean():.3f}')
        rows.append(row)
        print('  ' + '  |  '.join(bits))
    with tab_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f'saved {tab_path}')
    return (fig_path, tab_path)
if __name__ == '__main__':
    run()
