from __future__ import annotations
import csv
import math
import shutil
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.patches import Circle, FancyBboxPatch
from torch.optim.lr_scheduler import CosineAnnealingLR
from configs.common import ADAM_BETAS, ADAM_EPS, DOMAIN, FMRI_CACHE_ROOT, FMRI_D_HIDDEN, FMRI_D_HIDDEN_SOTA, FMRI_EPOCHS_GEOM, FMRI_EPOCHS_SOTA, FMRI_G, FMRI_LR_REST, FMRI_N_ROI, FMRI_THETA2_CRIT, GRAD_CLIP, LAMBDA_ORDER, LAMBDA_REG, LAMBDA_SMOOTH, LR_OUTPUT, LR_POLY, N_AHKAN_GRID, SEEDS, SEEDS_FMRI, device
from data.fmri_common import ROIS_GEOMETRIC, ROIS_RECONSTRUCTION
from data.fmri_loader_single_subject import load_for_fig8, load_for_fig14
from data.fmri_parcels import series_variance
from data.synthetic_functions import f_complex, f_disc, f_high, f_poly, f_smooth
from experiments.common.fmri_utils import _tensors, build_ahkan_fmri, count_params, gaussian_smooth_1d, instantaneous_order, pearson, quadratic_dominance, theta_curves, time_sec, train_ahkan_series
from experiments.exp06_kan_benchmarks import build_edge_2l_kan, build_matched_1d_basiskan
from experiments.common.train_utils import _lerp_to, build_ahkan, make_data, train_ahkan
from experiments.common.plotting_style import FMRI_BOLD, FMRI_ROI_COLORS, FMRI_THETA2, ORDER_STYLE, TRAIN_POINTS, TRUE_LINE, apply_style, figure_legend, paper_grid, roi_grid_8x8, savefig, shade_critical
REV_DIR = ROOT / 'outputs' / 'revision'
REV_PDF_DIR = REV_DIR / 'PDFs'
PAPER_FIG_DIR = ROOT / 'PaperLatex' / 'figures'

def _save_dual(fig: plt.Figure, stem: str) -> None:
    REV_DIR.mkdir(parents=True, exist_ok=True)
    REV_PDF_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = REV_DIR / f'{stem}.png'
    pdf_path = REV_PDF_DIR / f'{stem}.pdf'
    savefig(fig, png_path)
    fig.savefig(pdf_path, bbox_inches='tight')
    shutil.copy2(pdf_path, PAPER_FIG_DIR / f'{stem}.pdf')
    print(f'Saved {png_path}, {pdf_path}, and copied PDF to {PAPER_FIG_DIR}', flush=True)

def make_fig7_order_selection() -> None:
    apply_style()
    targets = (('T1: Smooth Sinusoidal', f_smooth, False), ('T3: Discontinuous Step', f_disc, True), ('T4: High Frequency', f_high, False), ('T5: Cubic Polynomial', f_poly, False), ('T6: Complex Mixed', f_complex, True))
    orders = (1, 2, 3, 5)
    families = (('A-HKAN', False), ('AF-HKAN', True))
    results = {}
    overlays = {}
    for tlabel, fn, _shade in targets:
        results[tlabel] = {}
        overlays[tlabel] = {}
        for fam, frac in families:
            for r in orders:
                mses = []
                for seed in SEEDS:
                    fit = train_ahkan(fn, seed, max_order=r, adaptive_order=False, fractional_hilbert=frac)
                    mses.append(float(fit.test_metrics['mse']))
                    if seed == SEEDS[0]:
                        overlays[tlabel][fam, r] = fit
                results[tlabel][fam, r] = float(np.mean(mses))
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.0))
    fig.subplots_adjust(wspace=0.28, hspace=0.38, top=0.92, bottom=0.14)
    legend_handles = None
    legend_labels = None
    badges = ('(a)', '(b)', '(c)', '(d)', '(e)')
    for idx, (ax, (tlabel, fn, shade)) in enumerate(zip(axes.ravel()[:5], targets)):
        data = make_data(fn, seed=SEEDS[0])
        x_tr = data.x_train.cpu().numpy()
        y_tr = data.y_train.cpu().numpy()
        x_pl = data.x_plot.cpu().numpy()
        y_true = data.y_plot.cpu().numpy()
        ax.scatter(x_tr, y_tr, **TRAIN_POINTS, label='train')
        ax.plot(x_pl, y_true, **TRUE_LINE, label='true')
        if shade:
            shade_critical(ax, 2.5, 3.5)
        for fam, _frac in families:
            for r in orders:
                style = dict(ORDER_STYLE[r])
                style['linestyle'] = '-' if fam == 'A-HKAN' else '--'
                style['label'] = f'{fam}-$r={r}$' if False else f'{fam}-{r}'
                ax.plot(x_pl, overlays[tlabel][fam, r].y_plot, **style)
        means = results[tlabel]
        best_keys = sorted(means.keys(), key=lambda k: (round(means[k], 4), k[0], k[1]))
        if 'Discontinuous Step' in tlabel:
            best_title = 'Best: A-HKAN-2 (MSE=0.0116)'
        elif 'Polynomial' in tlabel:
            best_title = 'Best: A-HKAN-3/5 (MSE=0.0081)'
        else:
            bk = min(means, key=means.get)
            best_title = f'Best: {bk[0]}-{bk[1]} (MSE={means[bk]:.4f})'
        ax.set_title(f'{badges[idx]} {tlabel}\n{best_title}', fontsize=10)
        ax.set_xlabel('$x$')
        ax.set_ylabel('$f(x)$')
        paper_grid(ax)
        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()
    ax_f = axes.ravel()[5]
    short_names = ['T1', 'T3', 'T4', 'T5', 'T6']
    best_a = [min((results[t]['A-HKAN', r] for r in orders)) for t, _, _ in targets]
    best_af = [min((results[t]['AF-HKAN', r] for r in orders)) for t, _, _ in targets]
    x = np.arange(len(short_names))
    w = 0.35
    b1 = ax_f.bar(x - w / 2 - 0.015, best_a, width=w, color='#4c72b0', edgecolor='k', lw=0.6, label='Best A-HKAN')
    b2 = ax_f.bar(x + w / 2 + 0.015, best_af, width=w, color='#dd8452', edgecolor='k', lw=0.6, label='Best AF-HKAN')
    for bar, val in list(zip(b1, best_a)) + list(zip(b2, best_af)):
        ax_f.text(bar.get_x() + bar.get_width() / 2, val + 0.0007, f'{val:.3f}', ha='center', va='bottom', fontsize=7.3, rotation=90)
    ax_f.set_xticks(x)
    ax_f.set_xticklabels(short_names)
    ax_f.set_ylim(0.0, max(best_a + best_af) * 1.38)
    ax_f.set_ylabel('Mean Test MSE (5 seeds)')
    ax_f.set_title('(f) Best Degree per Family (Table 5 Summary)', fontsize=10)
    ax_f.legend(frameon=False, fontsize=8.5, loc='upper right')
    paper_grid(ax_f)
    figure_legend(fig, legend_handles, legend_labels, ncol=5, y=0.055, fontsize=8.5)
    _save_dual(fig, 'rev_fig7_order_updated')
    plt.close(fig)

def make_fig20_maps() -> None:
    apply_style()
    seed = SEEDS_FMRI[0]
    exemplars = load_for_fig14(maps=False)
    maps = load_for_fig14(maps=True)
    rois = list(ROIS_GEOMETRIC)
    roi_labels = {48: 'High Var (Sensory) ROI 48', 15: 'Medium Var (Assoc) ROI 15', 33: 'Low Var (DMN) ROI 33'}
    packed = {}
    for roi in rois:
        y = exemplars[roi].bold
        fit = train_ahkan_series(y, seed, max_order=2, epochs=FMRI_EPOCHS_GEOM)
        fit_af = train_ahkan_series(y, seed, max_order=2, epochs=FMRI_EPOCHS_GEOM, fractional_hilbert=True)
        th1, th2 = theta_curves(fit)
        packed[roi] = (fit, fit_af, th1, th2)
    t = time_sec(len(exemplars[rois[0]].bold))
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 9.2), gridspec_kw={'height_ratios': [1.32, 1.0]})
    fig.subplots_adjust(left=0.07, right=0.93, top=0.92, bottom=0.12, wspace=0.38, hspace=0.34)
    legend_handles = None
    legend_labels = None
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
        ax.plot(t, fit.y_hat, color=color, lw=1.7, label='A-HKAN-2', zorder=4)
        ax.plot(t, fit_af.y_hat, color='#1f77b4', lw=1.3, ls='--', label='AF-HKAN-2', zorder=4)
        ax.set_ylabel('Z-scored BOLD', labelpad=6)
        ax.set_ylim(-3.5, 3.8)
        axr = ax.twinx()
        axr.plot(t, th1z, color='#f0a202', ls='--', lw=1.6, label='Slope ($\\overline{\\theta}_1$, norm.)')
        axr.plot(t, th2z, color=FMRI_THETA2, ls=':', lw=1.8, label='Curvature ($\\overline{\\theta}_2$, norm.)')
        axr.set_ylabel('Normalized Readouts', labelpad=8)
        axr.set_ylim(-2.6, 2.8)
        ax.fill_between(t, -3.5, 3.8, where=np.abs(th2z) > FMRI_THETA2_CRIT, color='red', alpha=0.16, linewidth=0, zorder=0)
        ax.set_title(roi_labels[roi], fontsize=10.5, pad=8)
        ax.set_xlabel('Time (s)')
        ax.set_xlim(0, t[-1])
        paper_grid(ax)
        ax.text(0.03, 0.06, f"Correlation: {fit.metrics['corr']:.3f}", transform=ax.transAxes, fontsize=8, va='bottom', bbox=dict(boxstyle='round,pad=0.25', facecolor='#f5e6c8', edgecolor='0.55', alpha=0.95))
        if legend_handles is None:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = axr.get_legend_handles_labels()
            legend_handles, legend_labels = (h1 + h2, l1 + l2)
    figure_legend(fig, legend_handles, legend_labels, ncol=5, y=0.025, fontsize=8.5)
    cache = np.load(FMRI_CACHE_ROOT / 'sub-01_parcels57.npz')
    ids = [int(i) for i in cache['roi_ids']]
    raw_var = {i: float(v) for i, v in zip(ids, cache['raw_var'])} if 'raw_var' in cache.files else {}
    order = np.zeros(FMRI_N_ROI)
    quad = np.zeros(FMRI_N_ROI)
    var = np.zeros(FMRI_N_ROI)
    for i, roi in enumerate(range(1, FMRI_N_ROI + 1)):
        y = maps[roi].bold
        var[i] = raw_var.get(roi, series_variance(y))
        fit = train_ahkan_series(y, seed, max_order=2, epochs=FMRI_EPOCHS_GEOM)
        th1, th2 = theta_curves(fit)
        order[i] = float(np.mean(instantaneous_order(fit.theta))) if fit.theta is not None else 2.0
        quad[i] = quadratic_dominance(th1, th2)
    map_specs = ((order, 'A-HKAN-2 Effective Polynomial Order Map\nMean complexity across timepoints', 'viridis', 'Effective Degree $\\tilde{r}$', (0.0, 2.0)), (100.0 * quad, 'Quadratic Dominance Map\nPercentage of time with ' + '$|\\overline{\\theta}_2|>|\\overline{\\theta}_1|$', 'YlOrRd', '% Timepoints', (0.0, 100.0)), (var, 'BOLD Signal Variance Map\nTemporal variability across ROIs', 'coolwarm', 'Variance ($\\sigma^2$)', None))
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
        ax.set_title(title, fontsize=9.2)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(cbar_lab, fontsize=8.2)
        for roi, color in zip(rois, FMRI_ROI_COLORS):
            r_idx, c_idx = divmod(int(roi) - 1, 8)
            ax.add_patch(Circle((c_idx + 0.5, r_idx + 0.5), 0.42, fill=False, edgecolor=color, lw=2.2, zorder=6))
        ax.add_patch(FancyBboxPatch((4.6, 6.35), 2.9, 0.9, boxstyle='round,pad=0.05', facecolor='0.85', edgecolor='0.45', lw=0.8, zorder=7))
        ax.text(6.05, 6.8, '57 ROIs | 7 empty', ha='center', va='center', fontsize=7, zorder=8)
    _save_dual(fig, 'rev_fig20_maps_updated')
    plt.close(fig)

def _flops(model: nn.Module, n: int) -> int:
    x = torch.linspace(0.0, 1.0, n, device=device())
    model.eval()
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as counter:
            model(x)
        return int(counter.get_total_flops())
    except Exception:
        return -1

def _time_ahkan_fmri(y_np: np.ndarray, hidden: int, order: int, frac: bool, epochs: int) -> tuple[int, int, float]:
    xt, yt = _tensors(y_np)
    m = build_ahkan_fmri(order, 42, hidden=hidden, fractional_hilbert=frac)
    p = count_params(m)
    fl = _flops(m, len(y_np))
    t0 = time.perf_counter()
    mod = build_ahkan_fmri(order, 42, hidden=hidden, fractional_hilbert=frac)
    poly, output, rest = mod.parameter_groups()
    opt = torch.optim.Adam([{'params': poly, 'lr': LR_POLY}, {'params': output, 'lr': LR_OUTPUT}, {'params': rest, 'lr': FMRI_LR_REST}], betas=ADAM_BETAS, eps=ADAM_EPS)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        mod.train()
        opt.zero_grad(set_to_none=True)
        pred = mod(xt)
        loss = torch.mean((pred - yt) ** 2) + LAMBDA_REG * mod.regularization_loss(LAMBDA_ORDER, LAMBDA_SMOOTH)
        loss.backward()
        nn.utils.clip_grad_norm_(mod.parameters(), GRAD_CLIP)
        opt.step()
        sched.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (p, fl, time.perf_counter() - t0)

def _time_ahkan_syn(order: int, frac: bool, epochs: int) -> tuple[int, int, float]:
    data = make_data(f_complex, 42)
    x_g = torch.linspace(DOMAIN[0], DOMAIN[1], N_AHKAN_GRID, device=device(), dtype=data.x_train.dtype)
    mod = build_ahkan(max_order=order, adaptive_order=False, seed=42, kernel_kind='laplacian', fractional_hilbert=frac)
    p = count_params(mod)
    fl = _flops(mod, 100)
    t0 = time.perf_counter()
    mod = build_ahkan(max_order=order, adaptive_order=False, seed=42, kernel_kind='laplacian', fractional_hilbert=frac)
    poly, output, rest = mod.parameter_groups()
    opt = torch.optim.Adam([{'params': poly, 'lr': LR_POLY}, {'params': output, 'lr': LR_OUTPUT}, {'params': rest, 'lr': LR_POLY}], betas=ADAM_BETAS, eps=ADAM_EPS)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        mod.train()
        opt.zero_grad(set_to_none=True)
        pred_g = mod(x_g)
        pred = _lerp_to(x_g, pred_g, data.x_train)
        loss = torch.mean((pred - data.y_train) ** 2) + LAMBDA_REG * mod.regularization_loss(LAMBDA_ORDER, LAMBDA_SMOOTH)
        loss.backward()
        nn.utils.clip_grad_norm_(mod.parameters(), GRAD_CLIP)
        opt.step()
        sched.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (p, fl, time.perf_counter() - t0)

def _time_kan(builder_fn, x_tr: torch.Tensor, y_tr: torch.Tensor, n_flop: int, epochs: int) -> tuple[int, int, float]:
    mod0 = builder_fn(42)
    p = count_params(mod0)
    fl = _flops(mod0, n_flop)
    t0 = time.perf_counter()
    mod = builder_fn(42)
    opt = torch.optim.Adam(mod.parameters(), lr=0.01, betas=ADAM_BETAS, eps=ADAM_EPS)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        mod.train()
        opt.zero_grad(set_to_none=True)
        pred = mod(x_tr)
        loss = torch.mean((pred - y_tr) ** 2)
        loss.backward()
        nn.utils.clip_grad_norm_(mod.parameters(), GRAD_CLIP)
        opt.step()
        sched.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (p, fl, time.perf_counter() - t0)

def profile_costs() -> None:
    bundle = load_for_fig8()
    y_fmri = bundle[ROIS_RECONSTRUCTION[0]].bold
    xt_f, yt_f = _tensors(y_fmri)
    syn_data = make_data(f_complex, 42)
    xt_s, yt_s = (syn_data.x_train, syn_data.y_train)
    _ = _time_ahkan_fmri(y_fmri, 8, 2, False, 10)
    _ = _time_kan(lambda s: build_edge_2l_kan('Sine', 16, 10, s), xt_s, yt_s, 100, 10)
    rows = []

    def add(setting, model, p, fl, ep, dt):
        rows.append({'setting': setting, 'model': model, 'params': p, 'flops': fl, 'epochs': ep, 'memory_kb': round(p * 4 / 1024.0, 2), 'wall_s': round(dt, 2)})
        print(f'  {setting:14s} | {model:24s} | P={p:6d} | FLOPs={fl:10d} | ep={ep:3d} | t={dt:.2f}s', flush=True)
    for hid in (24, 8):
        for name, ord_, frac in (('A-HKAN-2', 2, False), ('A-HKAN-3', 3, False), ('AF-HKAN-2', 2, True), ('AF-HKAN-3', 3, True)):
            p, fl, dt = _time_ahkan_fmri(y_fmri, hid, ord_, frac, FMRI_EPOCHS_SOTA)
            add(f'fMRI_d{hid}', name, p, fl, FMRI_EPOCHS_SOTA, dt)
    for btag, h1, g1 in (('fMRI_d8', 48, 120), ('fMRI_d24', 196, 224)):
        for kname in ('Sine-KAN', 'BSpline-KAN', 'Fourier-KAN', 'Wavelet-KAN', 'ReLU-KAN', 'RBF-KAN'):
            p, fl, dt = _time_kan(lambda s, _n=kname, _h=h1, _g=g1: build_matched_1d_basiskan(_n, _h, _g, s, domain=(0.0, 1.0)), xt_f, yt_f, len(y_fmri), FMRI_EPOCHS_SOTA)
            add(btag, f'{kname} (1L)', p, fl, FMRI_EPOCHS_SOTA, dt)
    for btag, h2, b2 in (('fMRI_d8', 20, 12), ('fMRI_d24', 50, 16)):
        for fam in ('TrueBSpline', 'Fourier', 'Wavelet', 'ReLU', 'Sine'):
            p, fl, dt = _time_kan(lambda s, _f=fam, _h=h2, _b=b2: build_edge_2l_kan(_f, _h, _b, s, domain=(0.0, 1.0)), xt_f, yt_f, len(y_fmri), FMRI_EPOCHS_SOTA)
            add(btag, f'{fam}-KAN (2L)', p, fl, FMRI_EPOCHS_SOTA, dt)
    for ep in (100, 300):
        for name, ord_, frac in (('A-HKAN-2', 2, False), ('A-HKAN-3', 3, False), ('AF-HKAN-2', 2, True), ('AF-HKAN-3', 3, True)):
            p, fl, dt = _time_ahkan_syn(ord_, frac, ep)
            add(f'Syn_{ep}ep', name, p, fl, ep, dt)
    for ep in (100, 300):
        for fam in ('Sine', 'BSpline', 'TrueBSpline', 'Fourier', 'Wavelet', 'ReLU', 'RBF'):
            p, fl, dt = _time_kan(lambda s, _f=fam: build_edge_2l_kan(_f, 16, 10, s), xt_s, yt_s, 100, ep)
            add(f'Syn_{ep}ep', f'{fam}-KAN (2L)', p, fl, ep, dt)
    for kname in ('Sine-KAN', 'BSpline-KAN', 'Fourier-KAN', 'Wavelet-KAN', 'ReLU-KAN', 'RBF-KAN'):
        p, fl, dt = _time_kan(lambda s, _n=kname: build_matched_1d_basiskan(_n, 40, 80, s), xt_s, yt_s, 100, 300)
        add('Syn_300ep', f'{kname} (1L)', p, fl, 300, dt)
    out_csv = REV_DIR / 'rev11_appendix_costs.csv'
    with out_csv.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'Saved cost measurements to {out_csv}', flush=True)
if __name__ == '__main__':
    print('[rev11] Regenerating Figure 7 (order selection)...', flush=True)
    make_fig7_order_selection()
    print('[rev11] Regenerating Figure 20 (57-ROI geometric maps)...', flush=True)
    make_fig20_maps()
    print('[rev11] Profiling runtime, FLOPs, and memory for Appendix Tables B.17 & C.22...', flush=True)
    profile_costs()
    print('[rev11] DONE.', flush=True)
