from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from configs.common import FMRI_N_ROI, FMRI_SUBJECT_DEFAULT
from data.fmri_common import ROIS_CONNECTIVITY_SINGLE, ROIS_GEOMETRIC, ROIS_RECONSTRUCTION, ROIS_SCENE_TRANSITION, ROIS_SINGLE_SUBJECT_UNION, ROISeries, download_subjects, load_bold_json, load_bold_nifti, load_roi_cache, make_roi_series, missing_bold, print_download_plan, run1_files, save_roi_cache, subject_id, zscore_1d
from data.fmri_parcels import CACHE_TAG_PARCELS, assign_paper_roles, extract_57_series, load_roles, save_roles, summarize_roles
EXPERIMENT_ROIS = {'fig8': ROIS_RECONSTRUCTION, 'table3': ROIS_RECONSTRUCTION, 'fig9': ROIS_RECONSTRUCTION, 'table4': ROIS_RECONSTRUCTION, 'fig10': ROIS_SCENE_TRANSITION, 'fig11': ROIS_CONNECTIVITY_SINGLE, 'fig14': ROIS_GEOMETRIC, 'fig14_maps': tuple(range(1, FMRI_N_ROI + 1)), 'figa15': ROIS_CONNECTIVITY_SINGLE, 'all_single': ROIS_SINGLE_SUBJECT_UNION}

def download(subject: str | int=FMRI_SUBJECT_DEFAULT, method: str='auto') -> None:
    sid = subject_id(subject)
    print_download_plan([sid])
    download_subjects([sid], method=method)

def ensure_downloaded(subject: str | int=FMRI_SUBJECT_DEFAULT, method: str='auto') -> Path:
    sid = subject_id(subject)
    miss = missing_bold([sid])
    if miss:
        download(sid, method=method)
    fr = run1_files(sid)
    if not fr.bold.is_file():
        raise FileNotFoundError(fr.bold)
    return fr.bold

def _series_for_rois(cached: Dict[int, np.ndarray], mapping: Dict[int, int], roi_ids: Sequence[int], apply_roles: bool, sid: str) -> Dict[int, ROISeries]:
    out: Dict[int, ROISeries] = {}
    for roi in roi_ids:
        src = mapping[int(roi)] if apply_roles and int(roi) in mapping else int(roi)
        if src not in cached:
            raise KeyError(f'ROI {roi} (parcel {src}) missing from cache for sub-{sid}')
        out[int(roi)] = make_roi_series(sid, int(roi), cached[src])
    return out

def extract_and_cache(subject: str | int=FMRI_SUBJECT_DEFAULT, roi_ids: Optional[Sequence[int]]=None, atlas_path: Path | None=None, tag: str=CACHE_TAG_PARCELS) -> Dict[int, ROISeries]:
    del atlas_path
    sid = subject_id(subject)
    bold_path = ensure_downloaded(sid)
    if roi_ids is None:
        roi_ids = ROIS_SINGLE_SUBJECT_UNION
    bold, meta = load_bold_nifti(bold_path)
    print(f"[single] BOLD shape={meta['shape']}  from {bold_path}")
    means_raw = extract_57_series(bold)
    mapping = assign_paper_roles(means_raw)
    stats = summarize_roles(means_raw, mapping)
    means = {k: zscore_1d(v) for k, v in means_raw.items()}
    save_roles(sid, mapping, stats, tag=tag)
    save_roi_cache(sid, means, tag=tag, raw_var={k: float(np.var(v)) for k, v in means_raw.items()})
    print(f'[single] role map: {mapping}')
    for pid, st in stats.items():
        print(f"  paper ROI {pid:>2s} -> parcel {st['parcel']:2d}  AC={st['lag1_ac']:.3f}  var={st['var']:.4f}")
    return _series_for_rois(means, mapping, roi_ids, apply_roles=True, sid=sid)

def load_roi_bundle(subject: str | int=FMRI_SUBJECT_DEFAULT, roi_ids: Sequence[int]=ROIS_RECONSTRUCTION, tag: str=CACHE_TAG_PARCELS, extract_if_missing: bool=True, apply_roles: bool=True) -> Dict[int, ROISeries]:
    sid = subject_id(subject)
    try:
        cached = load_roi_cache(sid, tag=tag)
        mapping = load_roles(sid, tag=tag)
    except FileNotFoundError:
        if not extract_if_missing:
            raise
        extract_and_cache(sid, roi_ids=tuple(range(1, FMRI_N_ROI + 1)), tag=tag)
        cached = load_roi_cache(sid, tag=tag)
        mapping = load_roles(sid, tag=tag)
    return _series_for_rois(cached, mapping, roi_ids, apply_roles=apply_roles, sid=sid)

def load_for_fig8(subject: str | int=FMRI_SUBJECT_DEFAULT) -> Dict[int, ROISeries]:
    return load_roi_bundle(subject, ROIS_RECONSTRUCTION)

def load_for_fig9(subject: str | int=FMRI_SUBJECT_DEFAULT) -> Dict[int, ROISeries]:
    return load_for_fig8(subject)

def load_for_fig10(subject: str | int=FMRI_SUBJECT_DEFAULT) -> Dict[int, ROISeries]:
    return load_roi_bundle(subject, ROIS_SCENE_TRANSITION)

def load_for_fig11(subject: str | int=FMRI_SUBJECT_DEFAULT) -> Dict[int, ROISeries]:
    return load_roi_bundle(subject, ROIS_CONNECTIVITY_SINGLE)

def load_for_fig14(subject: str | int=FMRI_SUBJECT_DEFAULT, maps: bool=False) -> Dict[int, ROISeries]:
    rois = EXPERIMENT_ROIS['fig14_maps'] if maps else ROIS_GEOMETRIC
    return load_roi_bundle(subject, rois, apply_roles=not maps)

def load_for_figa15(subject: str | int=FMRI_SUBJECT_DEFAULT) -> Dict[int, ROISeries]:
    return load_for_fig11(subject)

def load_bold_meta(subject: str | int=FMRI_SUBJECT_DEFAULT) -> dict:
    fr = run1_files(subject)
    ensure_downloaded(subject)
    return {'subject': subject_id(subject), 'bold_path': str(fr.bold), 'json': load_bold_json(fr.bold_json), 'events_path': str(fr.events) if fr.events.is_file() else None, 'physio_path': str(fr.physio) if fr.physio.is_file() else None}

def main(argv: Optional[Sequence[str]]=None) -> None:
    p = argparse.ArgumentParser(description='Single-subject Forrest Gump loader (Fig 8–11, 14, A15).')
    p.add_argument('--subject', default=FMRI_SUBJECT_DEFAULT)
    p.add_argument('--download', action='store_true', help='download run-1 BOLD only')
    p.add_argument('--extract-rois', action='store_true', help='extract+cache ROI means')
    p.add_argument('--experiment', choices=sorted(EXPERIMENT_ROIS), default='all_single', help='which ROI set to extract (default: union for all single-subject figs)')
    p.add_argument('--method', choices=('auto', 'datalad', 'aws', 'https'), default='auto')
    p.add_argument('--plan-only', action='store_true')
    args = p.parse_args(argv)
    if args.plan_only:
        print_download_plan([args.subject])
        print(f'[single] ROIs for {args.experiment}: {EXPERIMENT_ROIS[args.experiment]}')
        return
    if args.download:
        download(args.subject, method=args.method)
    elif not args.extract_rois:
        download(args.subject, method=args.method)
    if args.extract_rois:
        rois = EXPERIMENT_ROIS[args.experiment]
        series = extract_and_cache(args.subject, roi_ids=rois)
        for roi, s in series.items():
            print(f'  ROI {roi:2d}  T={len(s.bold)}  mean={s.bold.mean():+.3e}  std={s.bold.std():.3f}')
if __name__ == '__main__':
    main()
