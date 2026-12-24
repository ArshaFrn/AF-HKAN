from __future__ import annotations
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from configs.common import FMRI_EPOCHS_SCENE, FMRI_EVENT_MIN_TR_SCENE, FMRI_TR, SEEDS_FMRI
from data.fmri_common import ROIS_SCENE_TRANSITION
from data.fmri_loader_single_subject import load_for_fig10
from experiments.common.fmri_utils import detect_events, train_ahkan_series

def load_scene_changes() -> dict[str, np.ndarray]:
    ann_dir = ROOT / 'data' / 'annotations'
    tsv_path = ann_dir / 'locations_run-1_events.tsv'
    rows = []
    with tsv_path.open(encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for r in reader:
            rows.append(r)
    setting_changes = []
    locale_changes = []
    major_loc_changes = []
    all_cuts = []
    prev_setting = None
    prev_locale = None
    prev_major = None
    for i, r in enumerate(rows):
        t = float(r['onset'])
        maj = r['major_location'].strip()
        set_key = (maj, r['setting'].strip(), r['time_of_day'].strip())
        loc_key = (maj, r['setting'].strip(), r['locale'].strip(), r['time_of_day'].strip())
        if i > 0:
            all_cuts.append(t)
            if set_key != prev_setting:
                setting_changes.append(t)
            if loc_key != prev_locale:
                locale_changes.append(t)
            if maj != prev_major:
                major_loc_changes.append(t)
        prev_setting = set_key
        prev_locale = loc_key
        prev_major = maj
    scenes_csv = []
    with (ann_dir / 'scenes.csv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            t = float(r['start'])
            if 0.0 < t <= 894.0:
                scenes_csv.append(t)
    return {'scenes_csv': np.array(sorted(scenes_csv), dtype=float), 'setting_changes_tsv': np.array(sorted(setting_changes), dtype=float), 'locale_changes_tsv': np.array(sorted(locale_changes), dtype=float), 'major_location_tsv': np.array(sorted(major_loc_changes), dtype=float), 'all_shot_cuts_tsv': np.array(sorted(all_cuts), dtype=float)}

def in_post_change_window(moments: np.ndarray, changes: np.ndarray, w_lo: float, w_hi: float) -> np.ndarray:
    if moments.size == 0 or changes.size == 0:
        return np.zeros(moments.size, dtype=bool)
    diff = moments[:, None] - changes[None, :]
    return np.any((diff >= w_lo) & (diff <= w_hi), axis=1)

def sample_random_8_moments(rng: np.random.Generator, n_samples: int, n_tr: int, min_sep_tr: int, k: int=8) -> np.ndarray:
    effective_max = n_tr - (k - 1) * (min_sep_tr - 1)
    out = np.empty((n_samples, k), dtype=int)
    shifts = np.arange(k) * (min_sep_tr - 1)
    for i in range(n_samples):
        ys = np.sort(rng.choice(effective_max, size=k, replace=False))
        out[i] = ys + shifts
    return out

def main() -> None:
    out_dir = ROOT / 'outputs' / 'revision'
    out_dir.mkdir(parents=True, exist_ok=True)
    boundaries = load_scene_changes()
    for bname, arr in boundaries.items():
        print(f'[annotations] {bname:22s}: count={len(arr):2d}, first5={np.round(arr[:5], 2)}')
    bundle = load_for_fig10()
    rois = list(ROIS_SCENE_TRANSITION)
    seed = SEEDS_FMRI[0]
    n_tr = len(bundle[rois[0]].bold)
    grid_t = np.arange(n_tr, dtype=float) * FMRI_TR
    rng = np.random.default_rng(42)
    n_mc = 10000
    rand_constrained = sample_random_8_moments(rng, n_mc, n_tr, FMRI_EVENT_MIN_TR_SCENE, k=8) * FMRI_TR
    rand_unconstrained = np.array([rng.choice(n_tr, size=8, replace=False) for _ in range(n_mc)]) * FMRI_TR
    windows = [('[0, 6]s', 0.0, 6.0), ('[0, 8]s', 0.0, 8.0), ('[0, 10]s', 0.0, 10.0), ('[2, 10]s', 2.0, 10.0), ('[0, 12]s', 0.0, 12.0)]
    rows = []
    for readout_mode, inc_gamma in (('gamma_weighted', True), ('unscaled_orig', False)):
        print(f'\n=== Scene-Change Validation (readout={readout_mode}) ===')
        roi_events = {}
        for roi in rois:
            y = bundle[roi].bold
            fit = train_ahkan_series(y, seed, max_order=2, epochs=FMRI_EPOCHS_SCENE)
            fit.model.eval()
            with torch.no_grad():
                th = fit.model.pou_weighted_theta(include_gamma=inc_gamma)[0].detach().cpu().numpy()
            th1 = th[:, 1]
            ev, _ = detect_events(th1, min_tr=FMRI_EVENT_MIN_TR_SCENE)
            ev_s = ev.astype(float) * FMRI_TR
            roi_events[roi] = ev_s
            print(f'  ROI {roi}: n_events={len(ev_s)}, times_s={ev_s.tolist()}')
        for bname, changes in boundaries.items():
            for wlabel, w_lo, w_hi in windows:
                grid_hits = in_post_change_window(grid_t, changes, w_lo, w_hi)
                analytical_expected = 8.0 * float(grid_hits.mean())
                mc_c = np.array([in_post_change_window(s, changes, w_lo, w_hi).sum() for s in rand_constrained])
                mc_u = np.array([in_post_change_window(s, changes, w_lo, w_hi).sum() for s in rand_unconstrained])
                for roi in rois:
                    ev_s = roi_events[roi]
                    hits = int(in_post_change_window(ev_s, changes, w_lo, w_hi).sum())
                    p_constrained = float(np.mean(mc_c >= hits))
                    p_unconstrained = float(np.mean(mc_u >= hits))
                    rows.append({'readout_mode': readout_mode, 'boundary_type': bname, 'n_boundaries': len(changes), 'window': wlabel, 'roi': roi, 'n_flagged': len(ev_s), 'hits_out_of_8': hits, 'rand_expected_analytical': analytical_expected, 'rand_constrained_mean': float(mc_c.mean()), 'rand_constrained_std': float(mc_c.std()), 'p_vs_constrained_random': p_constrained, 'p_vs_unconstrained_random': p_unconstrained, 'coverage_pct': 100.0 * float(grid_hits.mean())})
    csv_path = out_dir / 'rev07_scene_annotations.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('\n--- Highlight: setting_changes_tsv & scenes_csv (gamma_weighted & unscaled_orig) ---')
    for r in rows:
        if r['boundary_type'] in ('scenes_csv', 'setting_changes_tsv') and r['window'] in ('[0, 8]s', '[0, 10]s', '[2, 10]s'):
            print(f"  {r['readout_mode']:14s} | {r['boundary_type']:19s} ({r['n_boundaries']:2d}) | {r['window']:8s} | ROI {r['roi']} | hits={r['hits_out_of_8']}/8 | random={r['rand_constrained_mean']:.2f}±{r['rand_constrained_std']:.2f} (cov={r['coverage_pct']:.1f}%) | p={r['p_vs_constrained_random']:.3f}")
    print(f'Saved to {csv_path}')
if __name__ == '__main__':
    main()
