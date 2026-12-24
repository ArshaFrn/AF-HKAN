from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
from configs.common import OUTPUT_FIG, SEEDS, device
from data.synthetic_functions import f_disc, f_sharp
from experiments.common.kan_baseline import train_kan
from experiments.common.train_utils import make_data, train_ahkan
from experiments.common.plotting_style import DISC_LINE, MODEL_COLOR, MODEL_LINESTYLE, TRAIN_POINTS, TRUE_LINE, apply_style, figure_legend, gold_star, panel_label, savefig, shade_critical
SCENARIOS = (('sharp', 'Sharp transition', f_sharp, dict(span=(2.5, 3.5), disc=None)), ('disc', 'Discontinuous step', f_disc, dict(span=None, disc=3.0)))

def _run_one(fn, seed: int) -> dict:
    kan = train_kan(fn, seed)
    r2 = train_ahkan(fn, seed, max_order=2, adaptive_order=False)
    r5 = train_ahkan(fn, seed, max_order=5, adaptive_order=False)
    fr2 = train_ahkan(fn, seed, max_order=2, adaptive_order=False, fractional_hilbert=True)
    fr5 = train_ahkan(fn, seed, max_order=5, adaptive_order=False, fractional_hilbert=True)
    return {'KAN': kan, 'A-HKAN-r2': r2, 'A-HKAN-r5': r5, 'AF-HKAN-r2': fr2, 'AF-HKAN-r5': fr5}

def run() -> Path:
    apply_style()
    print(f'[fig3] device={device()}  seeds={SEEDS}')
    store = {}
    for key, title, fn, _ in SCENARIOS:
        store[key] = []
        for seed in SEEDS:
            print(f'[fig3] {title}  seed={seed}')
            store[key].append(_run_one(fn, seed))
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.2))
    fig.subplots_adjust(wspace=0.3, hspace=0.38, top=0.9, bottom=0.14)
    names = ('KAN', 'A-HKAN-r2', 'A-HKAN-r5', 'AF-HKAN-r2', 'AF-HKAN-r5')
    legend_handles = None
    for row, (key, title, fn, marks) in enumerate(SCENARIOS):
        data = make_data(fn, seed=42)
        x_tr = data.x_train.cpu().numpy()
        y_tr = data.y_train.cpu().numpy()
        x_pl = data.x_plot.cpu().numpy()
        y_true = data.y_plot.cpu().numpy()
        overlay = store[key][0]
        ax = axes[row, 0]
        ax.scatter(x_tr, y_tr, **TRAIN_POINTS, label='train')
        ax.plot(x_pl, y_true, **TRUE_LINE, label='true')
        if marks['span'] is not None:
            shade_critical(ax, *marks['span'])
        if marks['disc'] is not None:
            ax.axvline(marks['disc'], **DISC_LINE)
        for name in names:
            ax.plot(x_pl, overlay[name].y_plot, color=MODEL_COLOR[name], linestyle=MODEL_LINESTYLE[name], lw=1.9, label=name)
        ax.set_xlabel('$x$')
        ax.set_ylabel('$f(x)$')
        ax.set_title(f'{title} — fit')
        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()
        panel_label(ax, 'a' if row == 0 else 'd')
        ax = axes[row, 1]
        for name in names:
            err = np.abs(overlay[name].y_plot - y_true)
            ax.plot(x_pl, np.clip(err, 1e-06, None), color=MODEL_COLOR[name], linestyle=MODEL_LINESTYLE[name], lw=1.8, label=name)
        if marks['span'] is not None:
            shade_critical(ax, *marks['span'])
        if marks['disc'] is not None:
            ax.axvline(marks['disc'], **DISC_LINE)
        ax.set_yscale('log')
        ax.set_xlabel('$x$')
        ax.set_ylabel('$|f-\\hat f|$')
        ax.set_title(f'{title} — pointwise error')
        panel_label(ax, 'b' if row == 0 else 'e')
        ax = axes[row, 2]
        mse_lists = {name: [trial[name].test_metrics['mse'] for trial in store[key]] for name in names}
        data_bp = [mse_lists[name] for name in names]
        bp_kwargs = dict(patch_artist=True, medianprops=dict(color='k', linewidth=1.4), whiskerprops=dict(color='k'), capprops=dict(color='k'), flierprops=dict(marker='o', markersize=4, alpha=0.6))
        try:
            bp = ax.boxplot(data_bp, tick_labels=names, **bp_kwargs)
        except TypeError:
            bp = ax.boxplot(data_bp, labels=names, **bp_kwargs)
        for patch, name in zip(bp['boxes'], names):
            patch.set_facecolor(MODEL_COLOR[name])
            patch.set_alpha(0.75)
        means = {name: float(np.mean(mse_lists[name])) for name in names}
        best = min(means, key=means.get)
        best_idx = names.index(best)
        med = float(np.median(mse_lists[best]))
        gold_star(ax, best_idx + 1, med)
        ax.set_ylabel('test MSE')
        ax.set_title(f'{title} — MSE over 5 trials')
        ax.tick_params(axis='x', rotation=30, labelsize=7.5)
        panel_label(ax, 'c' if row == 0 else 'f')
        print(f'\n[{title}]')
        for name in names:
            arr = np.array(mse_lists[name])
            r2s = np.array([trial[name].test_metrics['r2'] for trial in store[key]])
            mark = ' *' if name == best else ''
            print(f'  {name:10s}  MSE {arr.mean():.4f} +/- {arr.std():.4f}   R2 {r2s.mean():.4f} +/- {r2s.std():.4f}{mark}')
    figure_legend(fig, legend_handles, legend_labels, ncol=7, y=0.06, fontsize=8)
    fig.suptitle('A-HKAN on sharp transitions and discontinuities', fontsize=13, y=0.98)
    out = OUTPUT_FIG / 'fig3.png'
    savefig(fig, out)
    plt.close(fig)
    return out
if __name__ == '__main__':
    run()
