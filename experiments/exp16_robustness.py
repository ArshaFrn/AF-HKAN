from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from configs.common import FMRI_D_HIDDEN, FMRI_EPOCHS_ROBUST, OUTPUT_FIG, SEEDS_FMRI
from data.fmri_common import ROIS_CONNECTIVITY_SINGLE
from data.fmri_loader_single_subject import load_for_figa15
from experiments.common.fmri_utils import CONN_SHORT, gaussian_smooth_1d, pair_matrix, pearson, savgol_second, sliding_window_corr, train_ahkan_series
from experiments.common.plotting_style import MODEL_COLOR, apply_style, panel_label, paper_grid, paper_legend, savefig
FWHM = (0.0, 2.0, 4.0, 6.0, 8.0)
NOISE = (0.25, 0.5, 1.0, 2.0)

def _upper(M: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(M.shape[0], k=1)
    return M[i, j]

def run() -> Path:
    apply_style()
    bundle = load_for_figa15()
    rois = list(ROIS_CONNECTIVITY_SINGLE)
    seed = SEEDS_FMRI[0]
    clean = [bundle[r].bold for r in rois]
    sw0 = _upper(pair_matrix(clean, sliding_window_corr))
    sg0 = _upper(pair_matrix([savgol_second(y) for y in clean], pearson))
    recon_r = {fw: [] for fw in FWHM}
    recon_af = {fw: [] for fw in FWHM}
    sw_by_fwhm = []
    for fw in FWHM:
        sm = [gaussian_smooth_1d(y, fw) for y in clean]
        sw_by_fwhm.append(_upper(pair_matrix(sm, sliding_window_corr)))
        for y in sm:
            fit = train_ahkan_series(y, seed, max_order=2, hidden=FMRI_D_HIDDEN, epochs=FMRI_EPOCHS_ROBUST)
            fit_af = train_ahkan_series(y, seed, max_order=2, hidden=FMRI_D_HIDDEN, epochs=FMRI_EPOCHS_ROBUST, fractional_hilbert=True)
            recon_r[fw].append(fit.metrics['corr'])
            recon_af[fw].append(fit_af.metrics['corr'])
        print(f'[A15] FWHM={fw:.0f}s  A-HKAN r={np.mean(recon_r[fw]):.3f}  AF-HKAN r={np.mean(recon_af[fw]):.3f}')
    sw_stab, sg_stab, ahkan_r, af_r = ([], [], [], [])
    rng = np.random.default_rng(seed)
    for sig in NOISE:
        noisy = [y + rng.normal(0.0, sig * y.std(), size=y.shape) for y in clean]
        sw_n = _upper(pair_matrix(noisy, sliding_window_corr))
        sg_n = _upper(pair_matrix([savgol_second(y) for y in noisy], pearson))
        sw_stab.append(float(spearmanr(sw0, sw_n).statistic))
        sg_stab.append(float(spearmanr(sg0, sg_n).statistic))
        rs = []
        rs_af = []
        for i, y in enumerate(noisy):
            fit = train_ahkan_series(y, seed, max_order=2, hidden=FMRI_D_HIDDEN, epochs=FMRI_EPOCHS_ROBUST)
            fit_af = train_ahkan_series(y, seed, max_order=2, hidden=FMRI_D_HIDDEN, epochs=FMRI_EPOCHS_ROBUST, fractional_hilbert=True)
            rs.append(pearson(fit.y_hat, clean[i]))
            rs_af.append(pearson(fit_af.y_hat, clean[i]))
        ahkan_r.append(float(np.mean(rs)))
        af_r.append(float(np.mean(rs_af)))
        print(f'[A15] noise={sig:.2f}  SW rho={sw_stab[-1]:.3f}  SG rho={sg_stab[-1]:.3f}  A-HKAN r={ahkan_r[-1]:.3f}  AF-HKAN r={af_r[-1]:.3f}')
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 7.4))
    fig.subplots_adjust(left=0.07, right=0.97, wspace=0.42, top=0.84, bottom=0.1)
    ax = axes[0]
    data = [np.array(recon_r[fw]) for fw in FWHM]
    parts = ax.violinplot(data, showmeans=False, showmedians=True, showextrema=True)
    for body in parts['bodies']:
        body.set_facecolor(MODEL_COLOR['A-HKAN-r2'])
        body.set_alpha(0.55)
        body.set_edgecolor('k')
    for key in ('cbars', 'cmins', 'cmaxes'):
        parts[key].set_color('0.15')
        parts[key].set_linewidth(0.8)
    parts['cmedians'].set_color('white')
    parts['cmedians'].set_linewidth(1.6)
    for i, vals in enumerate(data, start=1):
        ax.scatter(np.full(vals.shape, i), vals, s=22, c='white', edgecolors='k', linewidths=0.5, zorder=5)
    ax.set_xticks(np.arange(1, len(FWHM) + 1))
    ax.set_xticklabels([str(int(v)) for v in FWHM])
    ax.set_xlabel('FWHM (s)')
    ax.set_ylabel('A-HKAN reconstruction r')
    ax.set_title('Temporal smoothing')
    paper_grid(ax)
    panel_label(ax, 'a')
    ax = axes[1]
    mat = np.stack(sw_by_fwhm, axis=1)
    pair_names = [f'{CONN_SHORT[i]}-{CONN_SHORT[j]}' for i in range(6) for j in range(i + 1, 6)]
    im = ax.imshow(mat, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
    ax.set_xticks(np.arange(len(FWHM)))
    ax.set_xticklabels([f'{int(v)}s' for v in FWHM])
    ax.set_yticks(np.arange(mat.shape[0]))
    ax.set_yticklabels(pair_names, fontsize=7)
    ax.set_xlabel('Temporal smoothing FWHM')
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = float(mat[i, j])
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=6.5, color='white' if abs(val) > 0.55 else 'black')
    ax.set_title('SW connectivity per pair\nunder temporal smoothing\n(color = Pearson r)', fontsize=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label('SW Pearson r')
    panel_label(ax, 'b')
    ax = axes[2]
    ax.plot(NOISE, sw_stab, 'k-o', label='SW stability', lw=1.6)
    ax.plot(NOISE, sg_stab, 'g-s', label='SG stability', lw=1.6)
    ax.set_xlabel('noise $\\sigma$ (signal std)')
    ax.set_ylabel('Spearman ' + '$\\rho$')
    ax2 = ax.twinx()
    ax2.plot(NOISE, ahkan_r, color=MODEL_COLOR['A-HKAN-r2'], marker='^', label='A-HKAN vs clean', lw=1.6)
    ax2.plot(NOISE, af_r, color=MODEL_COLOR['AF-HKAN-r2'], marker='D', label='AF-HKAN vs clean', lw=1.6)
    ax2.set_ylabel('reconstruction r (vs clean)')
    ax.set_title('Noise injection')
    paper_grid(ax)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, frameon=True, fancybox=False, edgecolor='0.45')
    panel_label(ax, 'c')
    fig.suptitle('A-HKAN Robustness (Smoothing and Noise)', fontsize=13, fontweight='bold', y=0.98)
    fig_path = OUTPUT_FIG / 'figA15.png'
    savefig(fig, fig_path)
    plt.close(fig)
    return fig_path
if __name__ == '__main__':
    run()
