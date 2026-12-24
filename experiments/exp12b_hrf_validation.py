from __future__ import annotations
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scipy.stats import gamma as sp_gamma
from configs.common import FMRI_EPOCHS_SCENE, FMRI_EVENT_MIN_TR_SCENE, FMRI_TR, SEEDS_FMRI
from data.fmri_common import ROIS_SCENE_TRANSITION
from data.fmri_loader_single_subject import load_for_fig10
from experiments.common.fmri_utils import detect_events, gaussian_smooth_1d, train_ahkan_series
from experiments.exp12_scene_validation import in_post_change_window, load_scene_changes, sample_random_8_moments

def canonical_hrf(tr: float=FMRI_TR, duration: float=32.0) -> np.ndarray:
    t = np.arange(0.0, duration + 1e-09, tr, dtype=float)
    h = sp_gamma.pdf(t, 6.0) - 1.0 / 6.0 * sp_gamma.pdf(t, 16.0)
    s = np.sum(h)
    return h / s if abs(s) > 1e-12 else h

def main() -> None:
    out_dir = ROOT / 'outputs' / 'revision'
    out_dir.mkdir(parents=True, exist_ok=True)
    boundaries = load_scene_changes()
    bundle = load_for_fig10()
    rois = list(ROIS_SCENE_TRANSITION)
    seed = SEEDS_FMRI[0]
    n_tr = len(bundle[rois[0]].bold)
    grid_t = np.arange(n_tr, dtype=float) * FMRI_TR
    rng = np.random.default_rng(42)
    n_mc = 10000
    rand_constrained = sample_random_8_moments(rng, n_mc, n_tr, FMRI_EVENT_MIN_TR_SCENE, k=8) * FMRI_TR
    hrf = canonical_hrf(FMRI_TR)
    windows = [('[0, 10]s', 0.0, 10.0), ('[4, 12]s', 4.0, 12.0), ('[-2, 10]s', -2.0, 10.0)]
    models = {}
    for model_name, frac in (('A-HKAN-r2', False), ('AF-HKAN-r2', True)):
        models[model_name] = {}
        for roi in rois:
            y = bundle[roi].bold
            fit = train_ahkan_series(y, seed, max_order=2, epochs=FMRI_EPOCHS_SCENE, fractional_hilbert=frac)
            models[model_name][roi] = fit
    hrf_sigs = {}
    dhrf_abs = {}
    for bname, changes in boundaries.items():
        imp = np.zeros(n_tr, dtype=float)
        idx = np.clip(np.round(changes / FMRI_TR).astype(int), 0, n_tr - 1)
        imp[idx] = 1.0
        conv = np.convolve(imp, hrf)[:n_tr]
        hrf_sigs[bname] = conv
        dhrf_abs[bname] = np.abs(np.gradient(conv, FMRI_TR))
    rows = []
    print('=== Step 8b: Extended Windows & Continuous HRF Correlation ===')
    for model_name in ('A-HKAN-r2', 'AF-HKAN-r2'):
        for readout_mode, inc_gamma in (('gamma_weighted', True), ('unscaled_orig', False)):
            roi_data = {}
            for roi in rois:
                fit = models[model_name][roi]
                fit.model.eval()
                with torch.no_grad():
                    th = fit.model.pou_weighted_theta(include_gamma=inc_gamma)[0].detach().cpu().numpy()
                th1 = th[:, 1]
                ev, _ = detect_events(th1, min_tr=FMRI_EVENT_MIN_TR_SCENE)
                ev_s = ev.astype(float) * FMRI_TR
                th1_abs_s = np.abs(gaussian_smooth_1d(th1, fwhm_s=6.0))
                dbold_abs_s = np.abs(np.gradient(gaussian_smooth_1d(bundle[roi].bold, fwhm_s=6.0), FMRI_TR))
                roi_data[roi] = (ev_s, th1_abs_s, dbold_abs_s)
            for bname, changes in boundaries.items():
                conv = hrf_sigs[bname]
                dconv = dhrf_abs[bname]
                for wlabel, w_lo, w_hi in windows:
                    grid_hits = in_post_change_window(grid_t, changes, w_lo, w_hi)
                    mc_c = np.array([in_post_change_window(s, changes, w_lo, w_hi).sum() for s in rand_constrained])
                    for roi in rois:
                        ev_s, th1_abs_s, dbold_abs_s = roi_data[roi]
                        hits = int(in_post_change_window(ev_s, changes, w_lo, w_hi).sum())
                        p_val = float(np.mean(mc_c >= hits))
                        r_hrf = float(np.corrcoef(th1_abs_s, conv)[0, 1]) if np.std(conv) > 1e-12 else 0.0
                        r_dhrf = float(np.corrcoef(th1_abs_s, dconv)[0, 1]) if np.std(dconv) > 1e-12 else 0.0
                        r_bold_dhrf = float(np.corrcoef(dbold_abs_s, dconv)[0, 1]) if np.std(dconv) > 1e-12 else 0.0
                        rows.append({'model': model_name, 'readout_mode': readout_mode, 'boundary_type': bname, 'n_boundaries': len(changes), 'window': wlabel, 'roi': roi, 'hits_out_of_8': hits, 'rand_mean': float(mc_c.mean()), 'rand_std': float(mc_c.std()), 'p_constrained': p_val, 'r_abs_theta1_vs_hrf': r_hrf, 'r_abs_theta1_vs_abs_dhrf': r_dhrf, 'r_abs_dBOLD_vs_abs_dhrf': r_bold_dhrf})
    csv_path = out_dir / 'rev07b_hrf_continuous.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('\n--- Summary (scenes_csv & setting_changes_tsv, gamma_weighted) ---')
    for r in rows:
        if r['readout_mode'] == 'gamma_weighted' and r['boundary_type'] in ('scenes_csv', 'setting_changes_tsv'):
            print(f"  {r['model']:10s} | {r['boundary_type']:19s} | {r['window']:9s} | ROI {r['roi']} | hits={r['hits_out_of_8']}/8 (rand={r['rand_mean']:.2f}, p={r['p_constrained']:.3f}) | r(th1,hrf)={r['r_abs_theta1_vs_hrf']:+.3f} | r(th1,|dhrf|)={r['r_abs_theta1_vs_abs_dhrf']:+.3f} | r(|dBOLD|,|dhrf|)={r['r_abs_dBOLD_vs_abs_dhrf']:+.3f}")
    print(f'Saved to {csv_path}')
if __name__ == '__main__':
    main()
