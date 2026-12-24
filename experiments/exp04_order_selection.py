from __future__ import annotations
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
from configs.common import OUTPUT_FIG, OUTPUT_TAB, SEEDS, device
from data.synthetic_functions import ORDER_SELECTION
from experiments.common.train_utils import make_data, train_ahkan
from experiments.common.plotting_style import ORDER_STYLE, TRAIN_POINTS, TRUE_LINE, apply_style, figure_legend, savefig, shade_critical
ORDERS = (1, 2, 3, 5)
FAMILIES = (('A-HKAN', False), ('AF-HKAN', True))

def run() -> tuple[Path, Path]:
    apply_style()
    print(f'[fig4] device={device()}  runs={len(ORDER_SELECTION) * len(ORDERS) * len(FAMILIES) * len(SEEDS)}')
    results = {}
    overlays = {}
    for s_idx, (name, fn) in enumerate(ORDER_SELECTION.items()):
        results[name] = {(fam, r): [] for fam, _ in FAMILIES for r in ORDERS}
        overlays[name] = {}
        for fam, frac in FAMILIES:
            for r in ORDERS:
                for seed in SEEDS:
                    print(f'[fig4] {name:22s}  {fam}  r={r}  seed={seed}')
                    fit = train_ahkan(fn, seed, max_order=r, adaptive_order=False, fractional_hilbert=frac)
                    results[name][fam, r].append(fit.test_metrics)
                    if seed == SEEDS[0]:
                        overlays[name][fam, r] = fit
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 8.0))
    fig.subplots_adjust(wspace=0.28, hspace=0.38, top=0.9, bottom=0.14)
    legend_handles = None
    for ax, (name, fn) in zip(axes.ravel(), ORDER_SELECTION.items()):
        data = make_data(fn, seed=SEEDS[0])
        x_tr = data.x_train.cpu().numpy()
        y_tr = data.y_train.cpu().numpy()
        x_pl = data.x_plot.cpu().numpy()
        y_true = data.y_plot.cpu().numpy()
        ax.scatter(x_tr, y_tr, **TRAIN_POINTS, label='train')
        ax.plot(x_pl, y_true, **TRUE_LINE, label='true')
        if 'Sharp' in name or 'Discontinuous' in name or 'Complex' in name:
            shade_critical(ax, 2.5, 3.5)
        for fam, _frac in FAMILIES:
            for r in ORDERS:
                style = dict(ORDER_STYLE[r])
                style['linestyle'] = '-' if fam == 'A-HKAN' else '--'
                style['label'] = f'{fam} $r={r}$'
                ax.plot(x_pl, overlays[name][fam, r].y_plot, **style)
        means = {(fam, r): float(np.mean([m['mse'] for m in results[name][fam, r]])) for fam, _ in FAMILIES for r in ORDERS}
        best_key = min(means, key=means.get)
        best_fam, best_r = best_key
        ax.set_title(f'{name}\nbest {best_fam} $r={best_r}$, MSE={means[best_key]:.3f}', fontsize=10)
        ax.set_xlabel('$x$')
        ax.set_ylabel('$f(x)$')
        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()
    figure_legend(fig, legend_handles, legend_labels, ncol=5, y=0.06, fontsize=8)
    fig.suptitle('A-HKAN — systematic order selection across six function classes', fontsize=13, y=0.98)
    fig_path = OUTPUT_FIG / 'fig4.png'
    savefig(fig, fig_path)
    plt.close(fig)
    OUTPUT_TAB.mkdir(parents=True, exist_ok=True)
    tab_path = OUTPUT_TAB / 'table1.csv'
    rows = []
    print('\nTable 1')
    header = 'Scenario,Model,Order,MSE_mean,MSE_std,MAE_mean,MAE_std,R2_mean,R2_std,Rank'
    print(header)
    keys = [(fam, r) for fam, _ in FAMILIES for r in ORDERS]
    for name in ORDER_SELECTION:
        ranking = sorted(keys, key=lambda k: np.mean([m['mse'] for m in results[name][k]]))
        rank_of = {k: i + 1 for i, k in enumerate(ranking)}
        for fam, r in keys:
            mse = np.array([m['mse'] for m in results[name][fam, r]])
            mae = np.array([m['mae'] for m in results[name][fam, r]])
            r2 = np.array([m['r2'] for m in results[name][fam, r]])
            star = '*' if rank_of[fam, r] == 1 else ''
            row = {'Scenario': name, 'Model': fam, 'Order': f'r={r}', 'MSE_mean': f'{mse.mean():.4f}', 'MSE_std': f'{mse.std():.4f}', 'MAE_mean': f'{mae.mean():.4f}', 'MAE_std': f'{mae.std():.4f}', 'R2_mean': f'{r2.mean():.4f}', 'R2_std': f'{r2.std():.4f}', 'Rank': f'{rank_of[fam, r]}{star}'}
            rows.append(row)
            print(f"{name:22s} {fam:8s} r={r}  MSE {mse.mean():.4f}+/-{mse.std():.4f}  MAE {mae.mean():.4f}+/-{mae.std():.4f}  R2 {r2.mean():.4f}+/-{r2.std():.4f}  rank {row['Rank']}")
    with tab_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f'saved {tab_path}')
    return (fig_path, tab_path)
if __name__ == '__main__':
    run()
