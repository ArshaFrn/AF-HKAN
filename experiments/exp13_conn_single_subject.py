from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
from configs.common import FMRI_D_HIDDEN_CONN, FMRI_EPOCHS_CONN_SINGLE, OUTPUT_FIG, SEEDS_FMRI
from data.fmri_common import ROIS_CONNECTIVITY_SINGLE
from data.fmri_loader_single_subject import load_for_fig11
from experiments.common.fmri_utils import pair_matrix, pearson, sliding_window_corr, theta_curves, train_ahkan_series
from experiments.common.plotting_style import CONN_LABELS_SHORT, apply_style, conn_heatmap, savefig

def run() -> Path:
    apply_style()
    bundle = load_for_fig11()
    rois = list(ROIS_CONNECTIVITY_SINGLE)
    seed = SEEDS_FMRI[0]
    bold = [bundle[r].bold for r in rois]
    theta1, theta2 = ([], [])
    theta1_af, theta2_af = ([], [])
    for r, y in zip(rois, bold):
        print(f'[fig11] train A-HKAN-r2 and AF-HKAN-r2 on {r}')
        fit = train_ahkan_series(y, seed, max_order=2, hidden=FMRI_D_HIDDEN_CONN, epochs=FMRI_EPOCHS_CONN_SINGLE)
        fit_af = train_ahkan_series(y, seed, max_order=2, hidden=FMRI_D_HIDDEN_CONN, epochs=FMRI_EPOCHS_CONN_SINGLE, fractional_hilbert=True)
        t1, t2 = theta_curves(fit)
        t1a, t2a = theta_curves(fit_af)
        theta1.append(t1)
        theta2.append(t2)
        theta1_af.append(t1a)
        theta2_af.append(t2a)
    sw = pair_matrix(bold, sliding_window_corr)
    m1 = pair_matrix(theta1, pearson)
    m2 = pair_matrix(theta2, pearson)
    m1a = pair_matrix(theta1_af, pearson)
    m2a = pair_matrix(theta2_af, pearson)
    off = ~np.eye(len(rois), dtype=bool)
    mu_sw, mu_t1, mu_t2 = (float(sw[off].mean()), float(m1[off].mean()), float(m2[off].mean()))
    mu_t1a, mu_t2a = (float(m1a[off].mean()), float(m2a[off].mean()))
    up1 = 100.0 * float(np.mean(np.abs(m1[off]) > np.abs(sw[off])))
    up2 = 100.0 * float(np.mean(np.abs(m2[off]) > np.abs(sw[off])))
    up1a = 100.0 * float(np.mean(np.abs(m1a[off]) > np.abs(sw[off])))
    up2a = 100.0 * float(np.mean(np.abs(m2a[off]) > np.abs(sw[off])))
    print(f'  mean SW={mu_sw:.3f}  A-HKAN t1={mu_t1:.3f} t2={mu_t2:.3f}  AF-HKAN t1={mu_t1a:.3f} t2={mu_t2a:.3f}')
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 8.2))
    fig.subplots_adjust(left=0.07, right=0.9, top=0.9, bottom=0.1, wspace=0.18, hspace=0.32)
    specs = ((sw, 'Sliding Window', f'Mean FC = {mu_sw:.3f}'), (m1, 'A-HKAN $\\theta_1$', f'Mean FC = {mu_t1:.3f} ({up1:.1f}% ' + '$\\uparrow$)'), (m2, 'A-HKAN $\\theta_2$', f'Mean FC = {mu_t2:.3f} ({up2:.1f}% ' + '$\\uparrow$)'), (sw, 'Sliding Window', f'Mean FC = {mu_sw:.3f}'), (m1a, 'AF-HKAN $\\theta_1$', f'Mean FC = {mu_t1a:.3f} ({up1a:.1f}% ' + '$\\uparrow$)'), (m2a, 'AF-HKAN $\\theta_2$', f'Mean FC = {mu_t2a:.3f} ({up2a:.1f}% ' + '$\\uparrow$)'))
    for ax, (M, title, sub) in zip(axes.ravel(), specs):
        conn_heatmap(ax, M, CONN_LABELS_SHORT, cbar=False, annotate=True)
        ax.set_title(f'{title}\n{sub}', fontsize=10)
    fig.colorbar(axes[0, 0].collections[0], ax=axes.ravel().tolist(), fraction=0.025, pad=0.02, label='Pearson r')
    fig.suptitle('Derivative-Based Connectivity — Single Subject', fontsize=13, fontweight='bold', y=0.98)
    fig_path = OUTPUT_FIG / 'fig11.png'
    savefig(fig, fig_path)
    plt.close(fig)
    return fig_path
if __name__ == '__main__':
    run()
