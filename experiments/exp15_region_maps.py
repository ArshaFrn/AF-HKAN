from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch
from configs.common import FMRI_CACHE_ROOT, FMRI_EPOCHS_GEOM, FMRI_N_ROI, FMRI_THETA2_CRIT, OUTPUT_FIG, SEEDS_FMRI
from data.fmri_common import ROIS_GEOMETRIC
from data.fmri_loader_single_subject import load_for_fig14
from data.fmri_parcels import series_variance
from experiments.common.fmri_utils import gaussian_smooth_1d, instantaneous_order, pearson, quadratic_dominance, theta_curves, time_sec, train_ahkan_series
from experiments.common.plotting_style import FMRI_BOLD, FMRI_ROI_COLORS, FMRI_THETA2, apply_style, figure_legend, paper_grid, roi_grid_8x8, savefig
ROI_GEOM_LABELS = {48: 'High Var (Sensory) ROI 48', 15: 'Medium Var (Assoc) ROI 15', 33: 'Low Var (DMN) ROI 33'}

def _roi_cell(roi_idx_1based: int) -> tuple[float, float]:
    i = roi_idx_1based - 1
    r, c = divmod(i, 8)
    return (c + 0.5, r + 0.5)

def run() -> Path:
    apply_style()
    seed = SEEDS_FMRI[0]
    exemplars = load_for_fig14(maps=False)
    maps = load_for_fig14(maps=True)
    rois = list(ROIS_GEOMETRIC)
    packed = {}
    for roi in rois:
        y = exemplars[roi].bold
        print(f'[fig14] ROI {roi}  var={series_variance(y):.3f}')
        fit = train_ahkan_series(y, seed, max_order=2, epochs=FMRI_EPOCHS_GEOM)
        fit_af = train_ahkan_series(y, seed, max_order=2, epochs=FMRI_EPOCHS_GEOM, fractional_hilbert=True)
        th1, th2 = theta_curves(fit)
        packed[roi] = (fit, fit_af, th1, th2)
    t = time_sec(len(exemplars[rois[0]].bold))
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 9.4), gridspec_kw={'height_ratios': [1.35, 1.0]})
    fig.subplots_adjust(left=0.07, right=0.93, top=0.88, bottom=0.12, wspace=0.36, hspace=0.34)
    legend_handles = None
    for col, roi in enumerate(rois):
        color = FMRI_ROI_COLORS[col]
        fit, fit_af, th1, th2 = packed[roi]
        th1_s = gaussian_smooth_1d(th1, fwhm_s=8.0)
        th2_s = gaussian_smooth_1d(th2, fwhm_s=8.0)
        th1z = (th1_s - th1_s.mean()) / (th1_s.std() + 1e-12)
        th2z = (th2_s - th2_s.mean()) / (th2_s.std() + 1e-12)
        ax = axes[0, col]
        bold_kw = dict(FMRI_BOLD)
        bold_kw.update(color='0.55', lw=0.9, alpha=0.85, label='Raw BOLD')
        ax.plot(t, exemplars[roi].bold, **bold_kw)
        ax.plot(t, fit.y_hat, color=color, lw=1.7, label='A-HKAN Reconstruction', zorder=4)
        ax.plot(t, fit_af.y_hat, color='#1f77b4', lw=1.3, ls='--', label='AF-HKAN Reconstruction', zorder=4)
        ax.set_ylabel('Z-scored BOLD', labelpad=6)
        ax.set_ylim(-3.5, 3.8)
        axr = ax.twinx()
        axr.plot(t, th1z, color='#f0a202', ls='--', lw=1.6, label='Slope ($\\theta_1$, norm.)')
        axr.plot(t, th2z, color=FMRI_THETA2, ls=':', lw=1.8, label='Curvature ($\\theta_2$, norm.)')
        axr.set_ylabel('Normalized Derivatives', labelpad=8)
        axr.set_ylim(-2.6, 2.8)
        crit = FMRI_THETA2_CRIT
        ax.fill_between(t, -3.5, 3.8, where=np.abs(th2z) > crit, color='red', alpha=0.16, linewidth=0, zorder=0)
        ax.set_title(ROI_GEOM_LABELS[roi], fontsize=11, pad=8)
        ax.set_xlabel('Time (s)')
        ax.set_xlim(0, t[-1])
        paper_grid(ax)
        ax.text(0.03, 0.06, f"Correlation: {fit.metrics['corr']:.3f}", transform=ax.transAxes, fontsize=8, va='bottom', bbox=dict(boxstyle='round,pad=0.25', facecolor='#f5e6c8', edgecolor='0.55', alpha=0.95))
        if legend_handles is None:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = axr.get_legend_handles_labels()
            legend_handles, legend_labels = (h1 + h2, l1 + l2)
    figure_legend(fig, legend_handles, legend_labels, ncol=5, y=0.02, fontsize=8)
    cache = np.load(FMRI_CACHE_ROOT / 'sub-01_parcels57.npz')
    ids = [int(i) for i in cache['roi_ids']]
    raw_var = {i: float(v) for i, v in zip(ids, cache['raw_var'])} if 'raw_var' in cache.files else {}
    order = np.zeros(FMRI_N_ROI)
    quad = np.zeros(FMRI_N_ROI)
    order_af = np.zeros(FMRI_N_ROI)
    quad_af = np.zeros(FMRI_N_ROI)
    var = np.zeros(FMRI_N_ROI)
    for i, roi in enumerate(range(1, FMRI_N_ROI + 1)):
        y = maps[roi].bold
        var[i] = raw_var.get(roi, series_variance(y))
        print(f'[fig14] map ROI {roi:02d}')
        fit = train_ahkan_series(y, seed, max_order=2, epochs=FMRI_EPOCHS_GEOM)
        fit_af = train_ahkan_series(y, seed, max_order=2, epochs=FMRI_EPOCHS_GEOM, fractional_hilbert=True)
        th1, th2 = theta_curves(fit)
        th1_af, th2_af = theta_curves(fit_af)
        order[i] = float(np.mean(instantaneous_order(fit.theta))) if fit.theta is not None else 2.0
        quad[i] = quadratic_dominance(th1, th2)
        order_af[i] = float(np.mean(instantaneous_order(fit_af.theta))) if fit_af.theta is not None else 2.0
        quad_af[i] = quadratic_dominance(th1_af, th2_af)
    print(f'  mean order={order.mean():.3f}  quad%={100 * quad.mean():.1f}+/-{100 * quad.std():.1f}  r(order,var)={pearson(order, var):.3f}\n  AF-HKAN mean order={order_af.mean():.3f}  quad%={100 * quad_af.mean():.1f}+/-{100 * quad_af.std():.1f}  r(order,var)={pearson(order_af, var):.3f}')
    map_specs = ((order, 'A-HKAN Effective Polynomial Order Map\nMean complexity across all timepoints', 'viridis', 'Effective Order (0=Const, 1=Linear, 2=Quad)', (0.0, 2.0)), (100.0 * quad, 'Quadratic Dominance Map\nPercentage of time requiring ' + '$\\theta_2$', 'YlOrRd', '% Timepoints with Quadratic Dominance', (0.0, 100.0)), (var, 'BOLD Signal Variance Map\nTemporal variability across ROIs', 'coolwarm', 'Variance ($\\sigma^2$)', None))
    for col, (arr, title, cmap, cbar_lab, clim) in enumerate(map_specs):
        ax = axes[1, col]
        grid = roi_grid_8x8(arr)
        kw = dict(cmap=cmap, interpolation='nearest', aspect='equal')
        if clim is not None:
            kw['vmin'], kw['vmax'] = clim
        im = ax.imshow(grid, **kw)
        ax.set_xlabel('ROI Spatial Index (X)')
        ax.set_ylabel('ROI Spatial Index (Y)')
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_title(title, fontsize=9)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(cbar_lab, fontsize=8)
        for roi, color in zip(rois, FMRI_ROI_COLORS):
            cx, cy = _roi_cell(int(roi) if int(roi) <= 57 else (int(roi) - 1) % 57 + 1)
            ax.add_patch(Circle((cx, cy), 0.42, fill=False, edgecolor=color, lw=2.2, zorder=6))
        ax.add_patch(FancyBboxPatch((4.6, 6.35), 2.9, 0.9, boxstyle='round,pad=0.05', facecolor='0.85', edgecolor='0.45', lw=0.8, zorder=7))
        ax.text(6.05, 6.8, '57 ROIs | 7 empty', ha='center', va='center', fontsize=7, zorder=8)
    fig.suptitle('A-HKAN Geometric Interpretation and Spatial Adaptation Analysis\nTop: Pseudo-derivative visualization (slope & curvature) | Bottom: Spatial complexity maps revealing heterogeneous adaptation.', fontsize=12, fontweight='bold', y=0.98)
    fig_path = OUTPUT_FIG / 'fig14.png'
    savefig(fig, fig_path)
    plt.close(fig)
    return fig_path
if __name__ == '__main__':
    run()
