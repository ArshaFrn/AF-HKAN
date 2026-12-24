from __future__ import annotations
import csv
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from afhkan.layers.adaptive_kan import AdaptiveKANActivation
from configs.common import FMRI_D_HIDDEN, FMRI_EPOCHS_RECON, SEEDS_FMRI, SEEDS_SHORT
from data.fmri_common import ROIS_RECONSTRUCTION
from data.fmri_loader_single_subject import load_for_fig8
from data.synthetic_functions import f_burst, f_complex, f_disc, f_sharp, f_smooth
from experiments.common.fmri_utils import _tensors, train_ahkan_series
from experiments.common.train_utils import make_data, train_ahkan

@torch.no_grad()
def evaluate_trained_jumps(model, eval_input: torch.Tensor, is_fmri: bool=False) -> dict:
    model.eval()
    visited_zetas = {}
    hooks = []

    def make_hook(mod_name: str):

        def _hook(_mod, inp, _out):
            z = inp[0]
            visited_zetas[mod_name] = _mod.compress(z).detach()
        return _hook
    for name, mod in model.named_modules():
        if isinstance(mod, AdaptiveKANActivation) and 'fractional.order_net' not in name:
            hooks.append(mod.register_forward_hook(make_hook(name)))
    _ = model(eval_input)
    for h in hooks:
        h.remove()
    eps = 1e-06
    chart_stats = []
    for name, mod in model.named_modules():
        if not (isinstance(mod, AdaptiveKANActivation) and 'fractional.order_net' not in name):
            continue
        G = mod.kernel.grid_size
        C = mod.effective_gamma().shape[0]
        mu = mod.kernel.mu
        gamma_abs = mod.effective_gamma().detach().abs()

        def eval_phi(zeta_bc: torch.Tensor) -> torch.Tensor:
            loc = mod.kernel(zeta_bc)
            s = zeta_bc.unsqueeze(-1) - loc.mu_selected
            num = mod.basis(s, loc.node_indices)
            w = (num * loc.weights).sum(dim=-1)
            return w / loc.denominator if mod.use_pou_normalization else w
        zeta_dense = torch.linspace(0.001, 0.999, 2000, device=mu.device, dtype=mu.dtype)
        phi_dense = eval_phi(zeta_dense.view(1, 1, -1).expand(1, C, -1))[0]
        phi_range = (phi_dense.max(dim=-1).values - phi_dense.min(dim=-1).values).clamp_min(1e-08)
        interior = mu[1:-1]
        z_minus = (interior - eps).view(1, 1, -1).expand(1, C, -1)
        z_plus = (interior + eps).view(1, 1, -1).expand(1, C, -1)
        jumps_phi = (eval_phi(z_plus)[0] - eval_phi(z_minus)[0]).abs()
        rel_phi = 100.0 * (jumps_phi / phi_range.unsqueeze(-1))
        jumps_act = jumps_phi * gamma_abs.unsqueeze(-1)
        zv = visited_zetas[name][0]
        z_lo = zv.min(dim=-1).values.unsqueeze(-1)
        z_hi = zv.max(dim=-1).values.unsqueeze(-1)
        visited_mask = (interior.unsqueeze(0) >= z_lo) & (interior.unsqueeze(0) <= z_hi)
        visited_rel = rel_phi[visited_mask] if visited_mask.any() else torch.zeros(1, device=mu.device)
        visited_abs = jumps_phi[visited_mask] if visited_mask.any() else torch.zeros(1, device=mu.device)
        visited_act = jumps_act[visited_mask] if visited_mask.any() else torch.zeros(1, device=mu.device)
        mid = (G - 1) // 2
        chart_stats.append({'n_visited_boundaries': int(visited_mask.sum().item()), 'n_total_boundaries': int(visited_mask.numel()), 'all_max_rel_pct': float(rel_phi.max().item()), 'all_mean_rel_pct': float(rel_phi.mean().item()), 'all_max_abs_phi': float(jumps_phi.max().item()), 'all_max_abs_act': float(jumps_act.max().item()), 'visited_max_rel_pct': float(visited_rel.max().item()), 'visited_mean_rel_pct': float(visited_rel.mean().item()), 'visited_max_abs_phi': float(visited_abs.max().item()), 'visited_max_abs_act': float(visited_act.max().item()), 'mid_max_rel_pct': float(rel_phi[:, max(mid - 2, 0):mid + 2].max().item())})
    return chart_stats[0] if chart_stats else {}

def main() -> None:
    out_dir = ROOT / 'outputs' / 'revision'
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    syn_specs = [('T1_smooth', f_smooth, 'gaussian', 100), ('T2_sharp', f_sharp, 'gaussian', 100), ('T3_disc', f_disc, 'gaussian', 100), ('T6_complex', f_complex, 'laplacian', 60)]
    for tname, fn, kkind, epochs in syn_specs:
        for frac in (False, True):
            mname = 'AF-HKAN-r2' if frac else 'A-HKAN-r2'
            for mode_label, clamp_full, top_j_override in (('J=G_clamped(Eq9)', True, None), ('J=G_unique(no_clamp)', False, None)):
                mses, v_max_rels, v_mean_rels, a_max_rels, v_max_acts = ([], [], [], [], [])
                for seed in SEEDS_SHORT:
                    data = make_data(fn, seed)
                    from experiments.common.train_utils import _fit_ahkan, build_ahkan
                    mod = build_ahkan(max_order=2, adaptive_order=False, seed=seed, kernel_kind=kkind, fractional_hilbert=frac, clamp_full_window=clamp_full)
                    res = _fit_ahkan(mod, data, epochs=epochs)
                    mses.append(res.test_metrics['mse'])
                    eval_x = torch.linspace(0.0, 2.0 * np.pi, 512, device=data.x_train.device)
                    js = evaluate_trained_jumps(res.model, eval_x)
                    v_max_rels.append(js['visited_max_rel_pct'])
                    v_mean_rels.append(js['visited_mean_rel_pct'])
                    a_max_rels.append(js['all_max_rel_pct'])
                    v_max_acts.append(js['visited_max_abs_act'])
                rows.append({'domain': 'Synthetic', 'target': tname, 'model': mname, 'kernel': kkind, 'window': mode_label, 'mse_mean': float(np.mean(mses)), 'mse_std': float(np.std(mses)), 'visited_max_rel_pct': float(np.max(v_max_rels)), 'visited_mean_rel_pct': float(np.mean(v_mean_rels)), 'all_max_rel_pct': float(np.max(a_max_rels)), 'visited_max_abs_act': float(np.max(v_max_acts))})
    for tname, fn, kkind, epochs in [('T2_sharp', f_sharp, 'gaussian', 100), ('T6_complex', f_complex, 'laplacian', 60)]:
        mses, v_max_rels, v_mean_rels, a_max_rels, v_max_acts = ([], [], [], [], [])
        for seed in SEEDS_SHORT:
            data = make_data(fn, seed)
            from afhkan.models.regressor import AHKANRegressor
            from configs.common import BETA, D_HIDDEN, DOMAIN, G, KERNEL_SIGMA, MODES, NUM_LAYERS, device
            from experiments.common.train_utils import _fit_ahkan, set_seed
            set_seed(seed)
            mod = AHKANRegressor(hidden_channels=D_HIDDEN, num_layers=NUM_LAYERS, modes=MODES, grid_size=G, max_order=3, top_j=4, kernel_kind=kkind, beta=BETA, sigma_init=KERNEL_SIGMA[kkind], learnable_kernel_bandwidth=False, adaptive_order=True, domain_min=DOMAIN[0], domain_max=DOMAIN[1]).to(device())
            res = _fit_ahkan(mod, data, epochs=epochs)
            mses.append(res.test_metrics['mse'])
            eval_x = torch.linspace(0.0, 2.0 * np.pi, 512, device=data.x_train.device)
            js = evaluate_trained_jumps(res.model, eval_x)
            v_max_rels.append(js['visited_max_rel_pct'])
            v_mean_rels.append(js['visited_mean_rel_pct'])
            a_max_rels.append(js['all_max_rel_pct'])
            v_max_acts.append(js['visited_max_abs_act'])
        rows.append({'domain': 'Synthetic', 'target': tname, 'model': 'B4(J=4,soft<=3)', 'kernel': kkind, 'window': 'J=4_clamped', 'mse_mean': float(np.mean(mses)), 'mse_std': float(np.std(mses)), 'visited_max_rel_pct': float(np.max(v_max_rels)), 'visited_mean_rel_pct': float(np.mean(v_mean_rels)), 'all_max_rel_pct': float(np.max(a_max_rels)), 'visited_max_abs_act': float(np.max(v_max_acts))})
    bundle = load_for_fig8()
    for roi in ROIS_RECONSTRUCTION:
        y = bundle[roi].bold
        xt = _tensors(y)[0]
        for frac in (False, True):
            mname = 'AF-HKAN-r2' if frac else 'A-HKAN-r2'
            for mode_label, clamp_full in (('J=G_clamped(Eq9)', True), ('J=G_unique(no_clamp)', False)):
                mses, v_max_rels, v_mean_rels, a_max_rels, v_max_acts = ([], [], [], [], [])
                for seed in SEEDS_FMRI:
                    fit = train_ahkan_series(y, seed, max_order=2, hidden=FMRI_D_HIDDEN, epochs=FMRI_EPOCHS_RECON, fractional_hilbert=frac, clamp_full_window=clamp_full)
                    mses.append(fit.metrics['mse'])
                    js = evaluate_trained_jumps(fit.model, xt, is_fmri=True)
                    v_max_rels.append(js['visited_max_rel_pct'])
                    v_mean_rels.append(js['visited_mean_rel_pct'])
                    a_max_rels.append(js['all_max_rel_pct'])
                    v_max_acts.append(js['visited_max_abs_act'])
                rows.append({'domain': 'fMRI', 'target': f'ROI_{roi}', 'model': mname, 'kernel': 'laplacian', 'window': mode_label, 'mse_mean': float(np.mean(mses)), 'mse_std': float(np.std(mses)), 'visited_max_rel_pct': float(np.max(v_max_rels)), 'visited_mean_rel_pct': float(np.mean(v_mean_rels)), 'all_max_rel_pct': float(np.max(a_max_rels)), 'visited_max_abs_act': float(np.max(v_max_acts))})
    csv_path = out_dir / 'rev01_boundary_jumps.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('\n=== Step 2 Summary: Cell-Boundary Jumps in Trained Models ===')
    for r in rows:
        print(f"{r['domain']:9s} | {r['target']:10s} | {r['model']:16s} | {r['window']:20s} | MSE={r['mse_mean']:.4f}±{r['mse_std']:.4f} | visited_max={r['visited_max_rel_pct']:.3f}%  visited_mean={r['visited_mean_rel_pct']:.4f}%  all_max={r['all_max_rel_pct']:.3f}%  act_max={r['visited_max_abs_act']:.4f}")
    print(f'Saved to {csv_path}')
if __name__ == '__main__':
    main()
