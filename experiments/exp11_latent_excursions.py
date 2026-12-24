from __future__ import annotations
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
from configs.common import FMRI_EPOCHS_THETA, OUTPUT_FIG, OUTPUT_TAB, SEEDS_FMRI
from data.fmri_common import ROIS_RECONSTRUCTION
from data.fmri_loader_single_subject import load_for_fig9
from data.fmri_parcels import lag1_ac
from experiments.common.fmri_utils import detect_events, event_stats, theta_curves, time_sec, train_ahkan_series
from experiments.common.plotting_style import FMRI_BOLD, FMRI_ROI_COLORS, apply_style, event_triangles, figure_legend, mark_event_vlines, paper_grid, savefig
ROI_TITLES = {24: 'ROI 24 (Low AC)', 52: 'ROI 52 (High AC)', 12: 'ROI 12 (Interm.)'}

def run() -> tuple[Path, Path]:
    apply_style()
    bundle = load_for_fig9()
    rois = list(ROIS_RECONSTRUCTION)
    seed = SEEDS_FMRI[0]
    fits = {}
    events = {}
    stats = {}
    for roi in rois:
        y = bundle[roi].bold
        print(f'[fig9] ROI {roi}  AC={lag1_ac(y):.3f}')
        fit = train_ahkan_series(y, seed, max_order=2, epochs=FMRI_EPOCHS_THETA)
        fit_af = train_ahkan_series(y, seed, max_order=2, epochs=FMRI_EPOCHS_THETA, fractional_hilbert=True)
        th1, th2 = theta_curves(fit)
        ev, thr = detect_events(th1)
        fits[roi] = (fit, fit_af, th1, th2, thr)
        events[roi] = ev
        stats[roi] = event_stats(ev, th1, th2)
        stats[roi]['ac'] = lag1_ac(y)
        stats[roi]['corr'] = fit.metrics['corr']
        print(f"  A-HKAN corr={fit.metrics['corr']:.3f}  AF-HKAN corr={fit_af.metrics['corr']:.3f}  events={stats[roi]['n_events']}")
    t = time_sec(len(bundle[rois[0]].bold))
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.8))
    fig.subplots_adjust(wspace=0.28, hspace=0.38, top=0.88, bottom=0.14)
    top_handles = None
    bot_handles = None
    for col, roi in enumerate(rois):
        color = FMRI_ROI_COLORS[col]
        fit, fit_af, th1, th2, thr = fits[roi]
        ev = events[roi]
        peak_amp = float(np.max(np.abs(th1[ev]))) if ev.size else float(np.max(np.abs(th1)))
        ax = axes[0, col]
        ax.plot(t, bundle[roi].bold, **FMRI_BOLD)
        ax.plot(t, fit.y_hat, color=color, lw=2.4, label='A-HKAN-r2', zorder=4)
        ax.plot(t, fit_af.y_hat, color=color, lw=1.5, ls='--', label='AF-HKAN-r2', zorder=4)
        if ev.size:
            mark_event_vlines(ax, t[ev])
            event_triangles(ax, t[ev], fit.y_hat[ev], label=f'Events (n={len(ev)})')
        ax.set_title(f"{ROI_TITLES[roi]}\nFit Corr={fit.metrics['corr']:.3f}", fontsize=10)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Z-scored BOLD')
        ax.set_xlim(0, t[-1])
        ax.set_ylim(-3.2, 3.2)
        paper_grid(ax)
        if top_handles is None:
            top_handles, top_labels = ax.get_legend_handles_labels()
        axb = axes[1, col]
        axb.axhline(0.0, color='0.55', lw=0.8)
        axb.plot(t, th1, color=color, lw=2.0, label='A-HKAN Slope ($\\theta_1$)')
        if ev.size:
            event_triangles(axb, t[ev], th1[ev], label='Transitions')
        axb.set_title(f'Slope Analysis — {ROI_TITLES[roi]}\nPeak Amplitude: {peak_amp:.4f}', fontsize=10)
        axb.set_xlabel('Time (s)')
        axb.set_ylabel('Pseudo-Derivative $\\theta_1$')
        axb.set_xlim(0, t[-1])
        paper_grid(axb)
        if bot_handles is None:
            bot_handles, bot_labels = axb.get_legend_handles_labels()
    figure_legend(fig, top_handles + bot_handles, top_labels + bot_labels, ncol=5, y=0.06, fontsize=8)
    fig.suptitle('A-HKAN-Based Hemodynamic Response Function (HRF) Deconvolution\nPseudo-derivatives reveal ROI-specific HRF characteristics without explicit convolution modeling', fontsize=12, fontweight='bold', y=0.98)
    fig_path = OUTPUT_FIG / 'fig9.png'
    savefig(fig, fig_path)
    plt.close(fig)
    OUTPUT_TAB.mkdir(parents=True, exist_ok=True)
    tab_path = OUTPUT_TAB / 'table4.csv'
    rows = []
    print('\nTable 4')
    for roi in rois:
        st = stats[roi]
        t2 = f"{st['theta2_pos']}+ / {st['theta2_neg']}-"
        iei = 'n/a' if not np.isfinite(st['iei_mean']) else f"{st['iei_mean']:.0f}+/-{st['iei_std']:.0f}"
        width = 'n/a' if not np.isfinite(st['width']) else f"{st['width']:.1f}"
        row = {'ROI': ROI_TITLES[roi], 'AC1': f"{st['ac']:.3f}", 'Fit_Corr': f"{st['corr']:.3f}", 'Events': st['n_events'], 'IEI_s': iei, 'Theta1_width_s': width, 'Theta2_at_events': t2}
        rows.append(row)
        print(f"  {row['ROI']:22s}  AC {row['AC1']}  r {row['Fit_Corr']}  events {row['Events']}")
    with tab_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'saved {tab_path}')
    return (fig_path, tab_path)
if __name__ == '__main__':
    run()
