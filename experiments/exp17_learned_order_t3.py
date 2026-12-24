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
from configs.common import DOMAIN, EPOCHS, N_AHKAN_GRID, SEEDS, SEEDS_SHORT
from data.synthetic_functions import f_disc
from experiments.common.train_utils import _fit_ahkan, ahkan_predict, build_ahkan, make_data, metrics
from experiments.common.plotting_style import DISC_LINE, TRAIN_POINTS, TRUE_LINE, apply_style, panel_label, paper_grid, savefig

@torch.no_grad()
def eval_with_fixed_nu(model, data, nu_override: torch.Tensor | None) -> float:
    frac_mod = model.net.blocks[0].global_branch.fractional
    orig_nu_field = frac_mod.nu_field
    try:
        if nu_override is not None:

            def _const_nu(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
                out = nu_override.to(device=device, dtype=dtype)
                frac_mod._nu = out
                return out
            frac_mod.nu_field = _const_nu
        y_pred = ahkan_predict(model, data.x_test).cpu().numpy()
        return float(metrics(y_pred, data.y_test.cpu().numpy())['mse'])
    finally:
        frac_mod.nu_field = orig_nu_field

def main() -> None:
    out_dir = ROOT / 'outputs' / 'revision'
    out_dir.mkdir(parents=True, exist_ok=True)
    lo, hi = DOMAIN
    x_grid = np.linspace(lo, hi, N_AHKAN_GRID)
    configs = [('AF-HKAN-r2 (fixed deg=2)', dict(max_order=2, adaptive_order=False, learnable_kernel_bandwidth=False), SEEDS), ('AF-HKAN (fully adaptive, <=3)', dict(max_order=3, adaptive_order=True, learnable_kernel_bandwidth=True), SEEDS)]
    rows = []
    plot_bundle = {}
    for cfg_name, kw, seeds in configs:
        nu_fields_seed42 = None
        y_plot_seed42 = None
        y_const_seed42 = None
        data42 = None
        for seed in seeds:
            data = make_data(f_disc, seed)
            mod_af = build_ahkan(**kw, seed=seed, fractional_hilbert=True)
            res_af = _fit_ahkan(mod_af, data, epochs=EPOCHS)
            mse_af = res_af.test_metrics['mse']
            mod_af.eval()
            with torch.no_grad():
                x_g = torch.linspace(lo, hi, N_AHKAN_GRID, device=data.x_train.device)
                _ = mod_af(x_g)
                nu = mod_af.net.blocks[0].global_branch.fractional._nu.detach().clone()
            nu_np = nu[0].cpu().numpy()
            osc_per_ch = nu_np.max(axis=1) - nu_np.min(axis=1)
            mean_per_ch = nu.mean(dim=-1, keepdim=True).expand_as(nu)
            global_mean = nu.mean().expand_as(nu)
            ones = torch.ones_like(nu)
            mse_ch_mean = eval_with_fixed_nu(mod_af, data, mean_per_ch)
            mse_gl_mean = eval_with_fixed_nu(mod_af, data, global_mean)
            mse_one = eval_with_fixed_nu(mod_af, data, ones)
            mod_a = build_ahkan(**kw, seed=seed, fractional_hilbert=False)
            res_a = _fit_ahkan(mod_a, data, epochs=EPOCHS)
            mse_a_retrained = res_a.test_metrics['mse']
            if seed == 42:
                nu_fields_seed42 = nu_np
                y_plot_seed42 = res_af.y_plot
                data42 = data
                frac_mod = mod_af.net.blocks[0].global_branch.fractional
                orig_fn = frac_mod.nu_field
                frac_mod.nu_field = lambda n, dev, dt, _v=mean_per_ch: _v.to(dev, dt)
                with torch.no_grad():
                    y_const_seed42 = ahkan_predict(mod_af, data.x_plot).cpu().numpy()
                frac_mod.nu_field = orig_fn
            rows.append({'config': cfg_name, 'seed': seed, 'mse_learned_nu': mse_af, 'mse_const_ch_mean_eval': mse_ch_mean, 'mse_const_global_mean_eval': mse_gl_mean, 'mse_const_nu1_eval': mse_one, 'mse_retrained_nu1_AHKAN': mse_a_retrained, 'nu_global_mean': float(nu_np.mean()), 'nu_max_osc': float(osc_per_ch.max()), 'nu_mean_osc': float(osc_per_ch.mean())})
        plot_bundle[cfg_name] = (data42, nu_fields_seed42, y_plot_seed42, y_const_seed42)
    csv_path = out_dir / 'rev03_t3_learned_order.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('\n=== Step 4 Summary: T3 Learned Order Field & Constant-Order Intervention ===')
    for cfg_name, _, _ in configs:
        sub = [r for r in rows if r['config'] == cfg_name]
        for k in ('mse_learned_nu', 'mse_const_ch_mean_eval', 'mse_const_global_mean_eval', 'mse_const_nu1_eval', 'mse_retrained_nu1_AHKAN', 'nu_global_mean', 'nu_mean_osc', 'nu_max_osc'):
            vals = [r[k] for r in sub]
            print(f'  {cfg_name:30s} | {k:28s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}')
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    fig.subplots_adjust(wspace=0.25, hspace=0.42, top=0.84, bottom=0.14)
    h_top, l_top, h_bot, l_bot = (None, None, None, None)
    pretty_cfg = {'AF-HKAN-r2 (fixed deg=2)': 'AF-HKAN-2 ($r=2$)', 'AF-HKAN (fully adaptive, <=3)': 'AF-HKAN (adaptive $r \\leq 3$)'}
    for col, (cfg_name, _, _) in enumerate(configs):
        data42, nu_np, y_af, y_const = plot_bundle[cfg_name]
        x_pl = data42.x_plot.cpu().numpy()
        y_true = data42.y_plot.cpu().numpy()
        sub = [r for r in rows if r['config'] == cfg_name]
        m_af = np.mean([r['mse_learned_nu'] for r in sub])
        m_ch = np.mean([r['mse_const_ch_mean_eval'] for r in sub])
        m_n1 = np.mean([r['mse_const_nu1_eval'] for r in sub])
        m_re = np.mean([r['mse_retrained_nu1_AHKAN'] for r in sub])
        ax = axes[0, col]
        ax.scatter(data42.x_train.cpu().numpy(), data42.y_train.cpu().numpy(), **TRAIN_POINTS, label='Train ($n=100$)')
        ax.plot(x_pl, y_true, **TRUE_LINE, label='T3 true')
        ax.plot(x_pl, y_af, color='#1f77b4', lw=2.0, label='AF-HKAN fit (learned $\\nu(x)$)')
        ax.plot(x_pl, y_const, color='#d62728', ls='--', lw=1.6, label='Frozen channel mean $\\overline{\\nu}_c$')
        ax.axvline(3.0, **DISC_LINE, label='Jump $x=3$')
        ax.set_title(f'{pretty_cfg[cfg_name]}\nLearned $\\nu(x)$: {m_af:.4f} | Frozen $\\overline{{\\nu}}_c$: {m_ch:.4f}', fontsize=10.2)
        ax.set_xlabel('$x$')
        ax.set_ylabel('$f(x)$')
        paper_grid(ax)
        panel_label(ax, 'ab'[col])
        if col == 0:
            h_top, l_top = ax.get_legend_handles_labels()
        ax2 = axes[1, col]
        for c in range(nu_np.shape[0]):
            lbl = 'Channel fields $\\nu_c(x)$' if c == 0 else None
            ax2.plot(x_grid, nu_np[c], alpha=0.38, lw=1.1, color='#1f77b4', label=lbl)
        ax2.plot(x_grid, nu_np.mean(axis=0), color='#08306b', lw=2.3, label='Channel mean $\\overline{\\nu}(x)$')
        ax2.axhline(1.0, color='0.4', ls='--', lw=1.2, label='Classical $\\nu \\equiv 1$ (A-HKAN)')
        ax2.axvline(3.0, **DISC_LINE, label='Jump $x=3$')
        ax2.set_ylim(0.42, 1.66)
        ax2.set_title(f'Learned Order Field — {pretty_cfg[cfg_name]}\nFrozen $\\nu\\equiv 1$: {m_n1:.4f} | Retrained A-HKAN: {m_re:.4f}', fontsize=10.2)
        ax2.set_xlabel('$x$')
        ax2.set_ylabel('Hilbert order $\\nu_c(x)$')
        paper_grid(ax2)
        panel_label(ax2, 'cd'[col])
        if col == 0:
            h_bot, l_bot = ax2.get_legend_handles_labels()
    fig.legend(h_top, l_top, loc='upper center', bbox_to_anchor=(0.5, 0.99), ncol=5, frameon=False, fontsize=9.2, columnspacing=1.3)
    fig.legend(h_bot, l_bot, loc='upper center', bbox_to_anchor=(0.5, 0.065), ncol=4, frameon=False, fontsize=9.2, columnspacing=1.5)
    fig_path = out_dir / 'rev03_t3_learned_order.png'
    savefig(fig, fig_path)
    plt.close(fig)
    print(f'Saved {csv_path} and {fig_path}')
if __name__ == '__main__':
    main()
