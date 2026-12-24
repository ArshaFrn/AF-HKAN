from __future__ import annotations
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import find_peaks, savgol_filter
from scipy.stats import spearmanr
from configs.common import DOMAIN, N_AHKAN_GRID, SEEDS_SHORT
from data.synthetic_functions import f_complex, f_high, f_poly, f_sharp, f_smooth
from experiments.common.fmri_utils import pearson
from experiments.common.train_utils import _fit_ahkan, build_ahkan, make_data
from experiments.common.plotting_style import apply_style, panel_label, paper_grid, savefig

def exact_derivs(name: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if name == 'T1_smooth':
        y = f_smooth(x)
        dy = 2.0 * np.cos(2 * x) - 2.5 * np.sin(5 * x)
        d2y = -4.0 * np.sin(2 * x) - 12.5 * np.cos(5 * x)
        return (y, dy, d2y)
    if name == 'T2_sharp':
        y = f_sharp(x)
        t = np.tanh(12.0 * (x - 3.0))
        sech2 = 1.0 - t ** 2
        dy = 2.0 * np.cos(2 * x) + 18.0 * sech2
        d2y = -4.0 * np.sin(2 * x) - 432.0 * sech2 * t
        return (y, dy, d2y)
    if name == 'T4_high':
        y = f_high(x)
        dy = 2.0 * np.cos(2 * x) + 4.5 * np.cos(15 * x)
        d2y = -4.0 * np.sin(2 * x) - 67.5 * np.sin(15 * x)
        return (y, dy, d2y)
    if name == 'T5_poly':
        y = f_poly(x)
        dy = 0.3 * x ** 2 - x + 1.0
        d2y = 0.6 * x - 1.0
        return (y, dy, d2y)
    if name == 'T6_complex':
        y = f_complex(x)
        t = np.tanh(10.0 * (x - 3.0))
        sech2 = 1.0 - t ** 2
        dy = 2.0 * np.cos(2 * x) - 2.5 * np.sin(5 * x) + 0.4 * x + 10.0 * sech2
        d2y = -4.0 * np.sin(2 * x) - 12.5 * np.cos(5 * x) + 0.4 - 200.0 * sech2 * t
        return (y, dy, d2y)
    raise ValueError(name)

def _render_fig(fig_data: dict, out_dir: Path) -> Path:
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.8))
    fig.subplots_adjust(wspace=0.26, hspace=0.45, top=0.82, bottom=0.14)
    z = lambda a: (a - np.mean(a)) / (np.std(a) + 1e-12)
    h_top, l_top, h_bot, l_bot = (None, None, None, None)
    pretty = {'T1_smooth': 'T1 (Smooth)', 'T2_sharp': 'T2 (Steep front)', 'T5_poly': 'T5 (Cubic)'}
    sl = slice(4, -4)
    for col, tname in enumerate(('T1_smooth', 'T2_sharp', 'T5_poly')):
        xg, dy_ex, d2y_ex, th1, th2, dy_m, d2y_m = fig_data[tname]
        tlbl = pretty[tname]
        r_m1 = pearson(dy_m[sl], dy_ex[sl])
        r_th1 = pearson(th1[sl], dy_ex[sl])
        r_m2 = pearson(d2y_m[sl], d2y_ex[sl])
        r_th2 = pearson(th2[sl], d2y_ex[sl])
        ax = axes[0, col]
        ax.plot(xg, z(dy_ex), 'k-', lw=1.8, label="Exact $u'(x)$ (z)")
        ax.plot(xg, z(dy_m), color='#1f77b4', ls='--', lw=1.4, label="Fitted $u'_{\\Theta}(x)$ (z)")
        ax.plot(xg, z(th1), color='#d62728', lw=1.5, label='Readout $\\overline{\\theta}_1(x)$ (z)')
        ax.set_title(f"{tlbl} — First Deriv. (A-HKAN-2, seed 42)\n$r(u'_{{\\Theta}}, u')={r_m1:+.3f}$  |  $r(\\overline{{\\theta}}_1, u')={r_th1:+.3f}$", fontsize=9.8)
        ax.set_xlabel('$x$')
        if col == 0:
            ax.set_ylabel('Standardized value')
            h_top, l_top = ax.get_legend_handles_labels()
        paper_grid(ax)
        panel_label(ax, 'abc'[col])
        ax2 = axes[1, col]
        ax2.plot(xg, z(d2y_ex), 'k-', lw=1.8, label="Exact $u''(x)$ (z)")
        ax2.plot(xg, z(d2y_m), color='#1f77b4', ls='--', lw=1.4, label="Fitted $u''_{\\Theta}(x)$ (z)")
        ax2.plot(xg, z(th2), color='#7b2cbf', lw=1.5, label='Readout $\\overline{\\theta}_2(x)$ (z)')
        ax2.set_title(f"{tlbl} — Second Deriv. (A-HKAN-2, seed 42)\n$r(u''_{{\\Theta}}, u'')={r_m2:+.3f}$  |  $r(\\overline{{\\theta}}_2, u'')={r_th2:+.3f}$", fontsize=9.8)
        ax2.set_xlabel('$x$')
        if col == 0:
            ax2.set_ylabel('Standardized value')
            h_bot, l_bot = ax2.get_legend_handles_labels()
        paper_grid(ax2)
        panel_label(ax2, 'def'[col])
    fig.legend(h_top, l_top, loc='upper center', bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False, fontsize=9.5, columnspacing=2.0)
    fig.legend(h_bot, l_bot, loc='upper center', bbox_to_anchor=(0.5, 0.065), ncol=3, frameon=False, fontsize=9.5, columnspacing=2.0)
    fig_path = out_dir / 'rev02_exact_derivatives.png'
    savefig(fig, fig_path)
    plt.close(fig)
    return fig_path

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot-only', action='store_true', help='Re-train only the 3 seed-42 plot panels and regenerate PNG/PDF.')
    args = parser.parse_args()
    out_dir = ROOT / 'outputs' / 'revision'
    out_dir.mkdir(parents=True, exist_ok=True)
    lo, hi = DOMAIN
    x_grid_np = np.linspace(lo, hi, N_AHKAN_GRID)
    dx = float(x_grid_np[1] - x_grid_np[0])
    if args.plot_only:
        fig_data = {}
        for tname, fn, kkind in (('T1_smooth', f_smooth, 'gaussian'), ('T2_sharp', f_sharp, 'gaussian'), ('T5_poly', f_poly, 'gaussian')):
            _, dy_exact, d2y_exact = exact_derivs(tname, x_grid_np)
            data = make_data(fn, 42)
            mod = build_ahkan(max_order=2, adaptive_order=False, seed=42, kernel_kind=kkind, fractional_hilbert=False, gamma_mode='free')
            _fit_ahkan(mod, data, epochs=100)
            mod.eval()
            x_g = torch.linspace(lo, hi, N_AHKAN_GRID, device=data.x_train.device)
            with torch.no_grad():
                y_g = mod(x_g).detach().cpu().numpy()
                th = mod.pou_weighted_theta(include_gamma=True)[0].detach().cpu().numpy()
            dy_mod = np.gradient(y_g, dx)
            d2y_mod = np.gradient(dy_mod, dx)
            fig_data[tname] = (x_grid_np, dy_exact, d2y_exact, th[:, 1], th[:, 2], dy_mod, d2y_mod)
        fig_path = _render_fig(fig_data, out_dir)
        print(f'Re-rendered {fig_path}')
        return
    targets = ['T1_smooth', 'T2_sharp', 'T4_high', 'T5_poly', 'T6_complex']
    fns = {'T1_smooth': f_smooth, 'T2_sharp': f_sharp, 'T4_high': f_high, 'T5_poly': f_poly, 'T6_complex': f_complex}
    kernels = {'T1_smooth': 'gaussian', 'T2_sharp': 'gaussian', 'T4_high': 'gaussian', 'T5_poly': 'gaussian', 'T6_complex': 'laplacian'}
    rows = []
    fig_data = {}
    for tname in targets:
        fn = fns[tname]
        kkind = kernels[tname]
        _, dy_exact, d2y_exact = exact_derivs(tname, x_grid_np)
        for frac in (False, True):
            mname = 'AF-HKAN-r2' if frac else 'A-HKAN-r2'
            for gamma_mode in ('free', 'positive'):
                r_th1_dy, r_th2_d2y, abs_r_th1_dy, abs_r_th2_d2y = ([], [], [], [])
                r_mod1_dy, r_mod2_d2y, r_th1_mod1, r_th2_mod2 = ([], [], [], [])
                r_sg1_dy, r_sg2_d2y = ([], [])
                peak_sign_agree = []
                for seed in SEEDS_SHORT:
                    data = make_data(fn, seed)
                    mod = build_ahkan(max_order=2, adaptive_order=False, seed=seed, kernel_kind=kkind, fractional_hilbert=frac, gamma_mode=gamma_mode)
                    res = _fit_ahkan(mod, data, epochs=100)
                    mod.eval()
                    x_g = torch.linspace(lo, hi, N_AHKAN_GRID, device=data.x_train.device)
                    with torch.no_grad():
                        y_g = mod(x_g).detach().cpu().numpy()
                        th = mod.pou_weighted_theta(include_gamma=True)[0].detach().cpu().numpy()
                    th1, th2 = (th[:, 1], th[:, 2])
                    dy_mod = np.gradient(y_g, dx)
                    d2y_mod = np.gradient(dy_mod, dx)
                    order_idx = np.argsort(data.x_train.cpu().numpy())
                    y_interp_noisy = np.interp(x_grid_np, data.x_train.cpu().numpy()[order_idx], data.y_train.cpu().numpy()[order_idx])
                    dy_sg = savgol_filter(y_interp_noisy, window_length=31, polyorder=3, deriv=1, delta=dx)
                    d2y_sg = savgol_filter(y_interp_noisy, window_length=31, polyorder=3, deriv=2, delta=dx)
                    sl = slice(4, -4)
                    r1 = pearson(th1[sl], dy_exact[sl])
                    r2 = pearson(th2[sl], d2y_exact[sl])
                    r_th1_dy.append(r1)
                    r_th2_d2y.append(r2)
                    abs_r_th1_dy.append(abs(r1))
                    abs_r_th2_d2y.append(abs(r2))
                    r_mod1_dy.append(pearson(dy_mod[sl], dy_exact[sl]))
                    r_mod2_d2y.append(pearson(d2y_mod[sl], d2y_exact[sl]))
                    r_th1_mod1.append(pearson(th1[sl], dy_mod[sl]))
                    r_th2_mod2.append(pearson(th2[sl], d2y_mod[sl]))
                    r_sg1_dy.append(pearson(dy_sg[sl], dy_exact[sl]))
                    r_sg2_d2y.append(pearson(d2y_sg[sl], d2y_exact[sl]))
                    peaks, _ = find_peaks(np.abs(th1), distance=15)
                    if peaks.size > 0:
                        agree = float(np.mean(np.sign(th2[peaks]) == np.sign(d2y_exact[peaks])))
                        peak_sign_agree.append(agree)
                    if seed == 42 and gamma_mode == 'free' and (not frac) and (tname in ('T1_smooth', 'T2_sharp', 'T5_poly')):
                        fig_data[tname] = (x_grid_np, dy_exact, d2y_exact, th1, th2, dy_mod, d2y_mod)
                rows.append({'target': tname, 'model': mname, 'gamma_mode': gamma_mode, 'r_theta1_vs_exact_dy': float(np.mean(r_th1_dy)), 'abs_r_theta1_vs_exact_dy': float(np.mean(abs_r_th1_dy)), 'r_theta2_vs_exact_d2y': float(np.mean(r_th2_d2y)), 'abs_r_theta2_vs_exact_d2y': float(np.mean(abs_r_th2_d2y)), 'r_model_dy_vs_exact_dy': float(np.mean(r_mod1_dy)), 'r_model_d2y_vs_exact_d2y': float(np.mean(r_mod2_d2y)), 'r_theta1_vs_model_dy': float(np.mean(r_th1_mod1)), 'r_theta2_vs_model_d2y': float(np.mean(r_th2_mod2)), 'r_sg_dy_vs_exact_dy': float(np.mean(r_sg1_dy)), 'r_sg_d2y_vs_exact_d2y': float(np.mean(r_sg2_d2y)), 'peak_sign_match_rate': float(np.mean(peak_sign_agree)) if peak_sign_agree else float('nan')})
    csv_path = out_dir / 'rev02_exact_derivatives.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('\n=== Step 3 Summary: Readouts vs Exact Derivatives ===')
    for r in rows:
        if r['gamma_mode'] == 'free':
            print(f"{r['target']:10s} | {r['model']:10s} | r(th1, u')={r['r_theta1_vs_exact_dy']:+.3f} (|r|={r['abs_r_theta1_vs_exact_dy']:.3f}) | r(th2, u'')={r['r_theta2_vs_exact_d2y']:+.3f} (|r|={r['abs_r_theta2_vs_exact_d2y']:.3f}) | r(u'_fit, u')={r['r_model_dy_vs_exact_dy']:+.3f} | r(u''_fit, u'')={r['r_model_d2y_vs_exact_d2y']:+.3f} | peak sign agree={r['peak_sign_match_rate']:.2f}")
    fig_path = _render_fig(fig_data, out_dir)
    print(f'Saved {csv_path} and {fig_path}')
if __name__ == '__main__':
    main()
