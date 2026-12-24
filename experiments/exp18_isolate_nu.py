from __future__ import annotations
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from configs.common import FMRI_D_HIDDEN, FMRI_EPOCHS_RECON, SEEDS, SEEDS_FMRI, SEEDS_SHORT
from data.fmri_common import ROIS_RECONSTRUCTION
from data.fmri_loader_single_subject import load_for_fig8
from data.synthetic_functions import f_complex, f_disc, f_hybrid, f_smooth
from experiments.common.fmri_utils import count_params, train_ahkan_series
from experiments.common.train_utils import _fit_ahkan, build_ahkan, make_data

def main() -> None:
    out_dir = ROOT / 'outputs' / 'revision'
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    syn_variants = [('A-HKAN-r2(base,d=8)', dict(hidden_channels=8, grid_size=30, spectral_transform='hilbert')), ('A-HKAN-r2(match_d=10)', dict(hidden_channels=10, grid_size=30, spectral_transform='hilbert')), ('A-HKAN-r2(match_G=61)', dict(hidden_channels=8, grid_size=61, spectral_transform='hilbert')), ('Mod-Sym-r2', dict(hidden_channels=8, grid_size=30, spectral_transform='mod_symmetric')), ('Mod-Signed-r2', dict(hidden_channels=8, grid_size=30, spectral_transform='mod_signed')), ('Mod-Post-r2', dict(hidden_channels=8, grid_size=30, spectral_transform='mod_post')), ('AF-HKAN-r2', dict(hidden_channels=8, grid_size=30, spectral_transform='fractional_hilbert'))]
    syn_tasks = [('T1_smooth', f_smooth, 'gaussian', 100, SEEDS_SHORT), ('T3_disc', f_disc, 'gaussian', 100, SEEDS), ('T6_complex', f_complex, 'laplacian', 60, SEEDS_SHORT), ('T7_hybrid', f_hybrid, 'laplacian', 60, SEEDS_SHORT)]
    for tname, fn, kkind, epochs, seeds in syn_tasks:
        for mean_mode in ('zero_spectral', 'shared_dc_bypass', 'default'):
            for vname, vkw in syn_variants:
                mses = []
                n_params = 0
                for seed in seeds:
                    data = make_data(fn, seed)
                    mod = build_ahkan(max_order=2, adaptive_order=False, seed=seed, kernel_kind=kkind, mean_mode=mean_mode, **vkw)
                    n_params = count_params(mod)
                    res = _fit_ahkan(mod, data, epochs=epochs)
                    mses.append(res.test_metrics['mse'])
                rows.append({'domain': 'Synthetic_r2', 'target': tname, 'mean_mode': mean_mode, 'model': vname, 'params': n_params, 'mse_mean': float(np.mean(mses)), 'mse_std': float(np.std(mses)), 'corr_mean': float('nan')})
    adapt_variants = [('A-HKAN-adapt(base,d=8)', dict(hidden_channels=8, grid_size=30, spectral_transform='hilbert')), ('A-HKAN-adapt(match_d=10)', dict(hidden_channels=10, grid_size=30, spectral_transform='hilbert')), ('A-HKAN-adapt(match_G=54)', dict(hidden_channels=8, grid_size=54, spectral_transform='hilbert')), ('Mod-Sym-adapt', dict(hidden_channels=8, grid_size=30, spectral_transform='mod_symmetric')), ('Mod-Signed-adapt', dict(hidden_channels=8, grid_size=30, spectral_transform='mod_signed')), ('Mod-Post-adapt', dict(hidden_channels=8, grid_size=30, spectral_transform='mod_post')), ('AF-HKAN-adapt', dict(hidden_channels=8, grid_size=30, spectral_transform='fractional_hilbert'))]
    for mean_mode in ('zero_spectral', 'default'):
        for vname, vkw in adapt_variants:
            mses = []
            n_params = 0
            for seed in SEEDS:
                data = make_data(f_disc, seed)
                mod = build_ahkan(max_order=3, adaptive_order=True, learnable_kernel_bandwidth=True, seed=seed, kernel_kind='gaussian', mean_mode=mean_mode, **vkw)
                n_params = count_params(mod)
                res = _fit_ahkan(mod, data, epochs=100)
                mses.append(res.test_metrics['mse'])
            rows.append({'domain': 'Synthetic_adapt', 'target': 'T3_disc', 'mean_mode': mean_mode, 'model': vname, 'params': n_params, 'mse_mean': float(np.mean(mses)), 'mse_std': float(np.std(mses)), 'corr_mean': float('nan')})
    fmri_variants = [('A-HKAN-r2(base,d=24)', dict(hidden=24, grid_size=30, spectral_transform='hilbert')), ('A-HKAN-r2(match_d=25)', dict(hidden=25, grid_size=30, spectral_transform='hilbert')), ('A-HKAN-r2(match_G=61)', dict(hidden=24, grid_size=61, spectral_transform='hilbert')), ('Mod-Sym-r2', dict(hidden=24, grid_size=30, spectral_transform='mod_symmetric')), ('Mod-Signed-r2', dict(hidden=24, grid_size=30, spectral_transform='mod_signed')), ('Mod-Post-r2', dict(hidden=24, grid_size=30, spectral_transform='mod_post')), ('AF-HKAN-r2', dict(hidden=24, grid_size=30, spectral_transform='fractional_hilbert'))]
    bundle = load_for_fig8()
    for roi in ROIS_RECONSTRUCTION:
        y = bundle[roi].bold
        for mean_mode in ('zero_spectral', 'default'):
            for vname, vkw in fmri_variants:
                mses, corrs = ([], [])
                n_params = 0
                for seed in SEEDS_FMRI:
                    fit = train_ahkan_series(y, seed, max_order=2, epochs=FMRI_EPOCHS_RECON, mean_mode=mean_mode, **vkw)
                    n_params = count_params(fit.model)
                    mses.append(fit.metrics['mse'])
                    corrs.append(fit.metrics['corr'])
                rows.append({'domain': 'fMRI_r2', 'target': f'ROI_{roi}', 'mean_mode': mean_mode, 'model': vname, 'params': n_params, 'mse_mean': float(np.mean(mses)), 'mse_std': float(np.std(mses)), 'corr_mean': float(np.mean(corrs))})
    csv_path = out_dir / 'rev04_isolate_fractional_order.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('\n=== Step 5 Summary: Isolating Fractional Order Field (zero_spectral mean mode) ===')
    for r in rows:
        if r['mean_mode'] == 'zero_spectral':
            c_str = f" | corr={r['corr_mean']:.4f}" if not np.isnan(r['corr_mean']) else ''
            print(f"{r['domain']:15s} | {r['target']:10s} | {r['model']:25s} (P={r['params']:5d}) | MSE={r['mse_mean']:.4f}±{r['mse_std']:.4f}{c_str}")
    print(f'Saved to {csv_path}')
if __name__ == '__main__':
    main()
