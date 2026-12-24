from __future__ import annotations
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.stats import pearsonr
import torch
from afhkan.layers.adaptive_kan import AdaptiveKANActivation
from configs.common import FMRI_D_HIDDEN, FMRI_D_HIDDEN_CONN, FMRI_EPOCHS_CONN_MULTI, FMRI_EPOCHS_CONN_SINGLE, FMRI_EPOCHS_THETA, FMRI_SUBJECTS, SEEDS_FMRI
from data.fmri_common import ROIS_CONNECTIVITY_SINGLE, ROIS_RECONSTRUCTION
from data.fmri_loader_multisubject import load_for_fig12
from data.fmri_loader_single_subject import load_for_fig8, load_for_fig11
from data.fmri_parcels import lag1_ac
from experiments.common.fmri_utils import TABLE5_PAIRS, _tensors, detect_events, event_stats, pair_matrix, pearson, savgol_second, sliding_window_corr, train_ahkan_series

def _extract(fit, include_gamma: bool) -> tuple[np.ndarray, np.ndarray]:
    mod = fit.model
    mod.eval()
    with torch.no_grad():
        th = mod.pou_weighted_theta(include_gamma=include_gamma)[0].detach().cpu().numpy()
    return (th[:, 1], th[:, 2])

def _neg_gamma_count(model) -> int:
    cnt = 0
    for name, m in model.named_modules():
        if isinstance(m, AdaptiveKANActivation) and 'fractional.order_net' not in name:
            g = m.effective_gamma().detach().cpu().numpy()
            cnt += int((g < 0).sum())
    return cnt

def main() -> None:
    out_dir = ROOT / 'outputs' / 'revision'
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle11 = load_for_fig11()
    rois = list(ROIS_CONNECTIVITY_SINGLE)
    bold11 = [bundle11[r].bold for r in rois]
    sw11 = pair_matrix(bold11, sliding_window_corr)
    off = ~np.eye(len(rois), dtype=bool)
    print(f'=== Single-Subject Connectivity (SW Mean FC = {sw11[off].mean():.3f}) ===')
    single_rows = []
    for frac in (False, True):
        mname = 'AF-HKAN-r2' if frac else 'A-HKAN-r2'
        for gamma_mode in ('free', 'positive', 'fixed_one'):
            fits = [train_ahkan_series(y, SEEDS_FMRI[0], max_order=2, hidden=FMRI_D_HIDDEN_CONN, epochs=FMRI_EPOCHS_CONN_SINGLE, fractional_hilbert=frac, gamma_mode=gamma_mode) for y in bold11]
            neg_g = sum((_neg_gamma_count(f.model) for f in fits))
            for inc_g, rlabel in ((False, 'unscaled_act') if gamma_mode == 'free' else (True, 'gamma_weighted'), (True, 'gamma_weighted')):
                if gamma_mode != 'free' and rlabel == 'unscaled_act':
                    continue
                if gamma_mode == 'free' and inc_g and (rlabel == 'gamma_weighted'):
                    pass
                t1s, t2s = ([], [])
                for f in fits:
                    a, b = _extract(f, include_gamma=inc_g)
                    t1s.append(a)
                    t2s.append(b)
                m1 = pair_matrix(t1s, pearson)
                m2 = pair_matrix(t2s, pearson)
                single_rows.append({'model': mname, 'gamma_mode': gamma_mode, 'readout': rlabel, 'neg_gamma_channels': neg_g, 'theta1_mean_fc': float(m1[off].mean()), 'theta2_mean_fc': float(m2[off].mean()), 'V1_V2_t1': float(m1[0, 1]), 'V1_A1_t1': float(m1[0, 2]), 'D1_D2_t2': float(m2[4, 5])})
    seen = set()
    dedup_single = []
    for r in single_rows:
        k = (r['model'], r['gamma_mode'], r['readout'])
        if k not in seen:
            seen.add(k)
            dedup_single.append(r)
            print(f"  {r['model']:10s} | gamma={r['gamma_mode']:9s} | readout={r['readout']:14s} | neg_g={r['neg_gamma_channels']} | t1_MeanFC={r['theta1_mean_fc']:+.3f} | t2_MeanFC={r['theta2_mean_fc']:+.3f} | V1-V2(t1)={r['V1_V2_t1']:+.3f} | D1-D2(t2)={r['D1_D2_t2']:+.3f}")
    print('\n=== Multi-Subject Group Connectivity (15 subjects) ===')
    bundle12 = load_for_fig12()
    subjects = [s for s in FMRI_SUBJECTS if s in bundle12 and all((r in bundle12[s] for r in rois))]
    sw_all = np.stack([pair_matrix([bundle12[s][r].bold for r in rois], sliding_window_corr) for s in subjects])
    sg_all = np.stack([pair_matrix([savgol_second(bundle12[s][r].bold) for r in rois], pearson) for s in subjects])
    sw_mu = np.array([sw_all[:, i, j].mean() for i, j, _ in TABLE5_PAIRS])
    sg_mu = np.array([sg_all[:, i, j].mean() for i, j, _ in TABLE5_PAIRS])
    roi_short = ('Vis1', 'Vis2', 'Asc1', 'Asc2', 'DMN1', 'DMN2')
    iu_i, iu_j = np.triu_indices(len(rois), 1)
    all15_pairs = [(int(i), int(j), f'{roi_short[i]}-{roi_short[j]}') for i, j in zip(iu_i, iu_j)]
    sw_mu15 = np.array([sw_all[:, i, j].mean() for i, j, _ in all15_pairs])
    sg_mu15 = np.array([sg_all[:, i, j].mean() for i, j, _ in all15_pairs])
    group_rows = []
    group_rows_15 = []
    for gamma_mode in ('free', 'positive', 'fixed_one'):
        for frac in (False, True):
            mname = 'AF-HKAN-r2' if frac else 'A-HKAN-r2'
            fits_by_subj = []
            neg_g_total = 0
            for sid in subjects:
                seed = 42 + int(sid)
                s_fits = [train_ahkan_series(bundle12[sid][r].bold, seed, max_order=2, hidden=FMRI_D_HIDDEN_CONN, epochs=FMRI_EPOCHS_CONN_MULTI, dual_lr=True, fractional_hilbert=frac, gamma_mode=gamma_mode) for r in rois]
                neg_g_total += sum((_neg_gamma_count(f.model) for f in s_fits))
                fits_by_subj.append(s_fits)
            regimes = [('unscaled_act', False), ('gamma_weighted', True)] if gamma_mode == 'free' else [('gamma_weighted', True)]
            for rlabel, inc_g in regimes:
                t1_all, t2_all = ([], [])
                for s_fits in fits_by_subj:
                    th1s, th2s = ([], [])
                    for f in s_fits:
                        a, b = _extract(f, include_gamma=inc_g)
                        th1s.append(a)
                        th2s.append(b)
                    t1_all.append(pair_matrix(th1s, pearson))
                    t2_all.append(pair_matrix(th2s, pearson))
                t1_all = np.stack(t1_all)
                t2_all = np.stack(t2_all)
                t1_mu = np.array([t1_all[:, i, j].mean() for i, j, _ in TABLE5_PAIRS])
                t2_mu = np.array([t2_all[:, i, j].mean() for i, j, _ in TABLE5_PAIRS])
                t1_mu15 = np.array([t1_all[:, i, j].mean() for i, j, _ in all15_pairs])
                t2_mu15 = np.array([t2_all[:, i, j].mean() for i, j, _ in all15_pairs])
                r_sg_t2_10, p_sg_t2_10 = pearsonr(sg_mu, t2_mu)
                r_sg_t2_15, p_sg_t2_15 = pearsonr(sg_mu15, t2_mu15)
                flips_t1_15 = [lab for (_, _, lab), v, sv in zip(all15_pairs, t1_mu15, sw_mu15) if np.sign(v) != np.sign(sv)]
                flips_t2_15 = [lab for (_, _, lab), v, sv in zip(all15_pairs, t2_mu15, sw_mu15) if np.sign(v) != np.sign(sv)]
                print(f'  {mname:10s} | gamma={gamma_mode:9s} | {rlabel:14s} | neg_g={neg_g_total:2d} | t1_mean15={t1_all[:, off].mean():+.3f} t2_mean15={t2_all[:, off].mean():+.3f} | r15(t2,SG)={r_sg_t2_15:+.3f} (p={p_sg_t2_15:.4f}) [r10={r_sg_t2_10:+.3f}] | flips15_t1={flips_t1_15} flips15_t2={flips_t2_15}')
                for k_idx, (i, j, lab) in enumerate(TABLE5_PAIRS):
                    group_rows.append({'model': mname, 'gamma_mode': gamma_mode, 'readout': rlabel, 'neg_gamma_total': neg_g_total, 'pair': lab, 'sw_mean': float(sw_mu[k_idx]), 'sw_std': float(sw_all[:, i, j].std()), 'sg_mean': float(sg_mu[k_idx]), 'sg_std': float(sg_all[:, i, j].std()), 'theta1_mean': float(t1_mu[k_idx]), 'theta1_std': float(t1_all[:, i, j].std()), 'theta2_mean': float(t2_mu[k_idx]), 'theta2_std': float(t2_all[:, i, j].std()), 'mean15_sw': float(sw_all[:, off].mean()), 'mean15_sg': float(sg_all[:, off].mean()), 'mean15_t1': float(t1_all[:, off].mean()), 'mean15_t2': float(t2_all[:, off].mean()), 'r_t2_vs_sg': float(r_sg_t2_15), 'p_t2_vs_sg': float(p_sg_t2_15), 'r_t2_vs_sg_10': float(r_sg_t2_10), 'p_t2_vs_sg_10': float(p_sg_t2_10)})
                for k_idx, (i, j, lab) in enumerate(all15_pairs):
                    group_rows_15.append({'model': mname, 'gamma_mode': gamma_mode, 'readout': rlabel, 'neg_gamma_total': neg_g_total, 'pair': lab, 'sw_mean': float(sw_mu15[k_idx]), 'sw_std': float(sw_all[:, i, j].std()), 'sg_mean': float(sg_mu15[k_idx]), 'sg_std': float(sg_all[:, i, j].std()), 'theta1_mean': float(t1_mu15[k_idx]), 'theta1_std': float(t1_all[:, i, j].std()), 'theta2_mean': float(t2_mu15[k_idx]), 'theta2_std': float(t2_all[:, i, j].std()), 'mean15_sw': float(sw_all[:, off].mean()), 'mean15_sg': float(sg_all[:, off].mean()), 'mean15_t1': float(t1_all[:, off].mean()), 'mean15_t2': float(t2_all[:, off].mean()), 'r_t2_vs_sg_15': float(r_sg_t2_15), 'p_t2_vs_sg_15': float(p_sg_t2_15)})
    print('\n=== Table 9 Event Curvature Signs ===')
    bundle9 = load_for_fig8()
    event_rows = []
    for roi in ROIS_RECONSTRUCTION:
        y = bundle9[roi].bold
        ac_val = float(lag1_ac(y))
        for gamma_mode in ('free', 'positive', 'fixed_one'):
            fit = train_ahkan_series(y, SEEDS_FMRI[0], max_order=2, hidden=FMRI_D_HIDDEN, epochs=FMRI_EPOCHS_THETA, gamma_mode=gamma_mode)
            neg_g = _neg_gamma_count(fit.model)
            regimes = [('unscaled_act', False), ('gamma_weighted', True)] if gamma_mode == 'free' else [('gamma_weighted', True)]
            for rlabel, inc_g in regimes:
                th1, th2 = _extract(fit, include_gamma=inc_g)
                ev, _ = detect_events(th1)
                st = event_stats(ev, th1, th2)
                print(f"  ROI {roi} | gamma={gamma_mode:9s} | {rlabel:14s} | neg_g={neg_g:2d} | corr={fit.metrics['corr']:.3f} | events={st['n_events']} | IEI={st['iei_mean']:.1f}±{st['iei_std']:.1f} | width={st['width']:.1f} | t2(+/-)={st['theta2_pos']}/{st['theta2_neg']}")
                event_rows.append({'roi': roi, 'ac1': ac_val, 'gamma_mode': gamma_mode, 'readout': rlabel, 'neg_gamma_channels': neg_g, 'corr': float(fit.metrics['corr']), 'n_events': st['n_events'], 'iei_mean': float(st['iei_mean']), 'iei_std': float(st['iei_std']), 'width_s': float(st['width']), 'theta2_pos': st['theta2_pos'], 'theta2_neg': st['theta2_neg'], 'times_s': str(st['times_s'])})
    for fname, data in (('rev06_connectivity_single.csv', dedup_single), ('rev06_connectivity_group.csv', group_rows), ('rev06_connectivity_group_15pairs.csv', group_rows_15), ('rev06_event_signs.csv', event_rows)):
        p = out_dir / fname
        with p.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    print(f'\nSaved Step 7 CSVs to {out_dir}')
if __name__ == '__main__':
    main()
