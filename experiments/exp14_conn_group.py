from __future__ import annotations
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import ttest_1samp
from configs.common import FMRI_D_HIDDEN_CONN, FMRI_EPOCHS_CONN_MULTI, FMRI_SUBJECTS, OUTPUT_FIG, OUTPUT_TAB
from data.fmri_common import ROIS_CONNECTIVITY_SINGLE
from data.fmri_loader_multisubject import load_for_fig12
from experiments.common.fmri_utils import TABLE5_PAIRS, bh_fdr, pair_matrix, pearson, savgol_second, sliding_window_corr, theta_curves, train_ahkan_series
from experiments.common.plotting_style import CONN_LABELS_SHORT, SW_BAR, THETA1_BAR, THETA2_BAR, apply_style, conn_heatmap, paper_grid, paper_legend, savefig

def _mu_sd(arr: np.ndarray, i: int, j: int) -> tuple[float, float]:
    v = arr[:, i, j]
    return (float(v.mean()), float(v.std()))

def _number_scatter(ax, xs, ys) -> None:
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    ax.figure.canvas.draw()
    trans = ax.transData
    dots = trans.transform(np.column_stack([xs, ys]))
    used = list(dots)
    candidates = ((9, 7), (9, -11), (-14, 7), (-14, -11), (12, 0), (-16, 0), (0, 12), (0, -13), (14, 12), (-18, 10), (14, -14), (-18, -12))
    min_sep = 13.0
    for i, (x, y) in enumerate(zip(xs, ys), start=1):
        origin = trans.transform((x, y))
        best = candidates[0]
        best_score = -1.0
        for dx, dy in candidates:
            px, py = (origin[0] + dx, origin[1] + dy)
            dist = min((np.hypot(px - u[0], py - u[1]) for u in used))
            if dist > best_score:
                best_score = dist
                best = (dx, dy)
            if dist >= min_sep:
                best = (dx, dy)
                break
        dx, dy = best
        used.append((origin[0] + dx, origin[1] + dy))
        ax.annotate(str(i), (x, y), textcoords='offset points', xytext=(dx, dy), fontsize=9, fontweight='bold', color='0.1', ha='center', va='center', zorder=6)

def run() -> tuple[Path, Path, Path]:
    apply_style()
    bundle = load_for_fig12()
    rois = list(ROIS_CONNECTIVITY_SINGLE)
    subjects = [s for s in FMRI_SUBJECTS if s in bundle and all((r in bundle[s] for r in rois))]
    print(f'[fig12] subjects={len(subjects)}')
    sw_all, t1_all, t2_all, sg_all = ([], [], [], [])
    t1_af_all, t2_af_all = ([], [])
    for sid in subjects:
        bold = [bundle[sid][r].bold for r in rois]
        th1, th2, sg = ([], [], [])
        th1_af, th2_af = ([], [])
        seed = 42 + int(sid)
        print(f'  training sub-{sid}')
        for y in bold:
            fit = train_ahkan_series(y, seed, max_order=2, hidden=FMRI_D_HIDDEN_CONN, epochs=FMRI_EPOCHS_CONN_MULTI, dual_lr=True)
            fit_af = train_ahkan_series(y, seed, max_order=2, hidden=FMRI_D_HIDDEN_CONN, epochs=FMRI_EPOCHS_CONN_MULTI, dual_lr=True, fractional_hilbert=True)
            a, b = theta_curves(fit)
            aa, bb = theta_curves(fit_af)
            th1.append(a)
            th2.append(b)
            th1_af.append(aa)
            th2_af.append(bb)
            sg.append(savgol_second(y))
        sw_all.append(pair_matrix(bold, sliding_window_corr))
        t1_all.append(pair_matrix(th1, pearson))
        t2_all.append(pair_matrix(th2, pearson))
        t1_af_all.append(pair_matrix(th1_af, pearson))
        t2_af_all.append(pair_matrix(th2_af, pearson))
        sg_all.append(pair_matrix(sg, pearson))
    sw_all, t1_all = (np.stack(sw_all), np.stack(t1_all))
    t2_all, sg_all = (np.stack(t2_all), np.stack(sg_all))
    t1_af_all, t2_af_all = (np.stack(t1_af_all), np.stack(t2_af_all))
    n = 6
    off = ~np.eye(n, dtype=bool)
    labels = [p[2] for p in TABLE5_PAIRS]
    sw_mu = np.array([_mu_sd(sw_all, i, j)[0] for i, j, _ in TABLE5_PAIRS])
    t1_mu = np.array([_mu_sd(t1_all, i, j)[0] for i, j, _ in TABLE5_PAIRS])
    t2_mu = np.array([_mu_sd(t2_all, i, j)[0] for i, j, _ in TABLE5_PAIRS])
    sg_mu = np.array([_mu_sd(sg_all, i, j)[0] for i, j, _ in TABLE5_PAIRS])
    t1a_mu = np.array([_mu_sd(t1_af_all, i, j)[0] for i, j, _ in TABLE5_PAIRS])
    t2a_mu = np.array([_mu_sd(t2_af_all, i, j)[0] for i, j, _ in TABLE5_PAIRS])
    r_sg = pearson(sg_mu, t2_mu)
    n_pairs = len(TABLE5_PAIRS)
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 5.5), gridspec_kw={'width_ratios': [1.15, 1.0]})
    fig.subplots_adjust(wspace=0.3, top=0.82, bottom=0.18, left=0.07, right=0.86)
    ax = axes[0]
    x = np.arange(n_pairs)
    w = 0.15
    ax.bar(x - 2 * w, sw_mu, w, color=SW_BAR, edgecolor='k', linewidth=0.35, label='SW')
    ax.bar(x - w, t1_mu, w, color=THETA1_BAR, edgecolor='k', linewidth=0.35, label='A-HKAN $\\theta_1$')
    ax.bar(x, t2_mu, w, color=THETA2_BAR, edgecolor='k', linewidth=0.35, label='A-HKAN $\\theta_2$')
    ax.bar(x + w, t1a_mu, w, color='#1f77b4', edgecolor='k', linewidth=0.35, label='AF-HKAN $\\theta_1$')
    ax.bar(x + 2 * w, t2a_mu, w, color='#17becf', edgecolor='k', linewidth=0.35, label='AF-HKAN $\\theta_2$')
    ax.axhline(0.0, color='k', lw=1.0)
    for k in range(n_pairs):
        if np.sign(t1_mu[k]) != np.sign(sw_mu[k]) and abs(sw_mu[k]) > 1e-06 or (np.sign(t2_mu[k]) != np.sign(sw_mu[k]) and abs(sw_mu[k]) > 1e-06):
            y0 = min(sw_mu[k], t1_mu[k], t2_mu[k])
            y1 = max(sw_mu[k], t1_mu[k], t2_mu[k])
            ax.annotate('', xy=(x[k], y1 + 0.04), xytext=(x[k], max(y0 - 0.04, -0.75)), arrowprops=dict(arrowstyle='<->', color='#f0a202', lw=1.8, mutation_scale=10))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Mean Pearson r')
    ax.set_ylim(-0.85, 0.85)
    ax.set_title(f'SW vs A-HKAN $\\theta_1$ vs A-HKAN $\\theta_2$' + f'\n({n_pairs} valid pairs with SW available)', fontsize=10)
    paper_legend(ax, loc='upper right')
    paper_grid(ax)
    ax = axes[1]
    colors = [THETA1_BAR if v < 0 else SW_BAR for v in t2_mu]
    ax.scatter(sg_mu, t2_mu, c=colors, s=70, edgecolors='k', linewidths=0.5, zorder=5)
    xpad = 0.1 * (float(sg_mu.max()) - float(sg_mu.min()) + 1e-06)
    ypad = 0.22 * (float(t2_mu.max()) - float(t2_mu.min()) + 1e-06)
    ax.set_xlim(float(sg_mu.min()) - xpad, float(sg_mu.max()) + xpad)
    ax.set_ylim(float(t2_mu.min()) - ypad, float(t2_mu.max()) + ypad)
    pair_labels = [f'{i}. {lab}' for i, lab in enumerate(labels, start=1)]
    _number_scatter(ax, sg_mu, t2_mu)
    mean_sg = ax.axvline(float(np.mean(sg_mu)), color='0.45', ls='--', lw=1.2)
    ax.axhline(0.0, color='k', lw=1.0)
    ax.set_xlabel('SG 2nd Derivative r')
    ax.set_ylabel('A-HKAN $\\theta_2$ r')
    ax.set_title(f'A-HKAN $\\theta_2$ vs SG Baseline' + '\n' + f'$r(\\theta_2,\\mathrm{{SG}})={r_sg:.3f}$  (red=$\\theta_2<0$, blue=$\\theta_2>0$)', fontsize=10)
    proxy = [Line2D([0], [0], linestyle='none', marker='o', markersize=6.5, markerfacecolor=col, markeredgecolor='k', markeredgewidth=0.4) for col in colors]
    mean_proxy = Line2D([0], [0], color='0.45', ls='--', lw=1.2)
    ax.legend(proxy + [mean_proxy], pair_labels + ['Mean SG'], loc='center left', bbox_to_anchor=(1.04, 0.5), frameon=False, fontsize=8, labelspacing=0.55, handletextpad=0.5, borderaxespad=0.0, prop={'family': 'serif', 'weight': 'bold', 'size': 8})
    paper_grid(ax)
    fig.suptitle(f'A-HKAN $\\theta_2$ vs Sliding Window — Group Level ({len(subjects)} Subjects, {n_pairs} Valid Pairs)', fontsize=12, fontweight='bold', y=0.98)
    fig12 = OUTPUT_FIG / 'fig12.png'
    savefig(fig, fig12)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 8.4))
    fig.subplots_adjust(left=0.07, right=0.9, top=0.9, bottom=0.1, wspace=0.18, hspace=0.32)
    means = (sw_all.mean(0), t1_all.mean(0), t2_all.mean(0), t1_af_all.mean(0), t2_af_all.mean(0), sg_all.mean(0))
    titles = (('SW', 'Pearson r'), ('A-HKAN $\\theta_1$', 'Slope r'), ('A-HKAN $\\theta_2$', 'Curvature r'), ('AF-HKAN $\\theta_1$', 'Slope r'), ('AF-HKAN $\\theta_2$', 'Curvature r'), ('SG', 'SG r'))
    im = None
    for ax, M, (title, _cbar) in zip(axes.ravel(), means, titles):
        im = conn_heatmap(ax, M, CONN_LABELS_SHORT, cbar=False, annotate=True)
        mu = float(M[off].mean())
        ax.set_title(f'{title}\nMean FC = {mu:+.3f}', fontsize=10)
    cbar = fig.colorbar(axes[0, 0].collections[0], ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cbar.set_label('Pearson r')
    fig.suptitle(f'Group-level connectivity matrices (n={len(subjects)})', fontsize=12, fontweight='bold', y=0.98)
    fig13 = OUTPUT_FIG / 'fig13.png'
    savefig(fig, fig13)
    plt.close(fig)
    OUTPUT_TAB.mkdir(parents=True, exist_ok=True)
    tab = OUTPUT_TAB / 'table5.csv'
    rows, p_t1, p_t2 = ([], [], [])
    print('\nTable 5')
    for i, j, name in TABLE5_PAIRS:
        sw, t1, t2, sg = (sw_all[:, i, j], t1_all[:, i, j], t2_all[:, i, j], sg_all[:, i, j])
        p_t1.append(float(ttest_1samp(t1, 0.0).pvalue))
        p_t2.append(float(ttest_1samp(t2, 0.0).pvalue))
        dag_t1 = '†' if np.sign(t1.mean()) != np.sign(sw.mean()) else ''
        dag_t2 = '†' if np.sign(t2.mean()) != np.sign(sw.mean()) else ''
        row = {'ROI_Pair': name, 'SW': f'{sw.mean():+.3f}({sw.std():.2f})', 'theta1': f'{t1.mean():+.3f}({t1.std():.2f}){dag_t1}', 'theta2': f'{t2.mean():+.3f}({t2.std():.2f}){dag_t2}', 'AF_theta1': f'{t1_af_all[:, i, j].mean():+.3f}({t1_af_all[:, i, j].std():.2f})', 'AF_theta2': f'{t2_af_all[:, i, j].mean():+.3f}({t2_af_all[:, i, j].std():.2f})', 'SG': f'{sg.mean():+.3f}({sg.std():.2f})'}
        rows.append(row)
        print(f"  {name:12s}  SW {row['SW']:16s}  t1 {row['theta1']:16s}  t2 {row['theta2']}")
    rows.append({'ROI_Pair': 'Mean', 'SW': f'{float(sw_all[:, off].mean()):+.3f}', 'theta1': f'{float(t1_all[:, off].mean()):+.3f}', 'theta2': f'{float(t2_all[:, off].mean()):+.3f}', 'AF_theta1': f'{float(t1_af_all[:, off].mean()):+.3f}', 'AF_theta2': f'{float(t2_af_all[:, off].mean()):+.3f}', 'SG': f'{float(sg_all[:, off].mean()):+.3f}'})
    with tab.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['ROI_Pair', 'SW', 'theta1', 'theta2', 'AF_theta1', 'AF_theta2', 'SG'])
        w.writeheader()
        w.writerows(rows)
    print(f'saved {tab}')
    print(f'  FDR theta1 reject {int(bh_fdr(p_t1).sum())}/{len(p_t1)}  theta2 {int(bh_fdr(p_t2).sum())}/{len(p_t2)}')
    return (fig12, fig13, tab)
if __name__ == '__main__':
    run()
