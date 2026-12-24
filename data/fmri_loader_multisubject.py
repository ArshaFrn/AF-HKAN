from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from configs.common import FMRI_N_ROI, FMRI_SUBJECTS
from data.fmri_common import CONNECTIVITY_GROUP_LABELS, ROIS_CONNECTIVITY_SINGLE, ROISeries, download_subjects, load_bold_nifti, load_roi_cache, make_roi_series, missing_bold, print_download_plan, run1_files, save_roi_cache, subject_id, zscore_1d
from data.fmri_parcels import CACHE_TAG_PARCELS, assign_paper_roles, connectivity_sextet, extract_57_series, load_roles, save_roles, summarize_roles
DEFAULT_MULTI_ROIS = ROIS_CONNECTIVITY_SINGLE
CACHE_TAG = CACHE_TAG_PARCELS

def download_all_paper_subjects(method: str='auto') -> None:
    print_download_plan(FMRI_SUBJECTS)
    download_subjects(FMRI_SUBJECTS, method=method)

def download_subjects_subset(subjects: Sequence[str | int], method: str='auto') -> None:
    ids = [subject_id(s) for s in subjects]
    print_download_plan(ids)
    download_subjects(ids, method=method)

def ensure_all_downloaded(method: str='auto') -> List[str]:
    miss = missing_bold(FMRI_SUBJECTS)
    if miss:
        print(f'[multi] missing BOLD for subjects: {miss}')
        download_subjects(miss, method=method)
    still = missing_bold(FMRI_SUBJECTS)
    if still:
        raise FileNotFoundError(f'BOLD still missing after download: {still}')
    return list(FMRI_SUBJECTS)

def extract_subject(subject: str | int, roi_ids: Sequence[int]=DEFAULT_MULTI_ROIS, atlas_path=None) -> Dict[int, ROISeries]:
    del atlas_path
    sid = subject_id(subject)
    fr = run1_files(sid)
    if not fr.bold.is_file():
        raise FileNotFoundError(fr.bold)
    bold, meta = load_bold_nifti(fr.bold)
    print(f"[multi] sub-{sid}  BOLD shape={meta['shape']}")
    means_raw = extract_57_series(bold)
    mapping = assign_paper_roles(means_raw)
    save_roles(sid, mapping, summarize_roles(means_raw, mapping), tag=CACHE_TAG)
    means = {k: zscore_1d(v) for k, v in means_raw.items()}
    save_roi_cache(sid, means, tag=CACHE_TAG, raw_var={k: float(np.var(v)) for k, v in means_raw.items()})
    sextet = connectivity_sextet(means, mapping)
    requested = {int(r): sextet[int(r)] for r in roi_ids if int(r) in sextet}
    return {roi: make_roi_series(sid, roi, y) for roi, y in requested.items()}

def load_subject_rois(subject: str | int, roi_ids: Sequence[int]=DEFAULT_MULTI_ROIS, extract_if_missing: bool=True) -> Dict[int, ROISeries]:
    sid = subject_id(subject)
    try:
        cached = load_roi_cache(sid, tag=CACHE_TAG)
        mapping = load_roles(sid, tag=CACHE_TAG)
        if not mapping:
            mapping = assign_paper_roles(cached)
        sextet = connectivity_sextet(cached, mapping)
        return {roi: make_roi_series(sid, roi, sextet[roi]) for roi in roi_ids if roi in sextet}
    except FileNotFoundError:
        if not extract_if_missing:
            raise
        return extract_subject(sid, roi_ids=roi_ids)

def extract_all(subjects: Sequence[str | int]=FMRI_SUBJECTS, roi_ids: Sequence[int]=DEFAULT_MULTI_ROIS, method: str='auto') -> Dict[str, Dict[int, ROISeries]]:
    ids = [subject_id(s) for s in subjects]
    miss = missing_bold(ids)
    if miss:
        download_subjects(miss, method=method)
    out: Dict[str, Dict[int, ROISeries]] = {}
    for sid in ids:
        out[sid] = extract_subject(sid, roi_ids=roi_ids)
    return out

def load_for_fig12(subjects: Sequence[str | int]=FMRI_SUBJECTS, roi_ids: Sequence[int]=DEFAULT_MULTI_ROIS, extract_if_missing: bool=True) -> Dict[str, Dict[int, ROISeries]]:
    out: Dict[str, Dict[int, ROISeries]] = {}
    for sub in subjects:
        out[subject_id(sub)] = load_subject_rois(sub, roi_ids=roi_ids, extract_if_missing=extract_if_missing)
    return out

def load_for_fig13(subjects: Sequence[str | int]=FMRI_SUBJECTS, roi_ids: Sequence[int]=DEFAULT_MULTI_ROIS, extract_if_missing: bool=True) -> Dict[str, Dict[int, ROISeries]]:
    return load_for_fig12(subjects, roi_ids=roi_ids, extract_if_missing=extract_if_missing)

def load_for_table5(subjects: Sequence[str | int]=FMRI_SUBJECTS, roi_ids: Sequence[int]=DEFAULT_MULTI_ROIS, extract_if_missing: bool=True) -> Dict[str, Dict[int, ROISeries]]:
    return load_for_fig12(subjects, roi_ids=roi_ids, extract_if_missing=extract_if_missing)

def connectivity_roi_labels(roi_ids: Sequence[int]=DEFAULT_MULTI_ROIS) -> Dict[int, str]:
    if len(roi_ids) != len(CONNECTIVITY_GROUP_LABELS):
        raise ValueError('expected 6 ROIs for the connectivity sextet')
    return {int(r): lab for r, lab in zip(roi_ids, CONNECTIVITY_GROUP_LABELS)}

def stack_subjects_roi(bundle: Dict[str, Dict[int, ROISeries]], roi: int) -> np.ndarray:
    rows = []
    for sid in sorted(bundle):
        rows.append(bundle[sid][roi].bold)
    return np.stack(rows, axis=0)

def main(argv: Optional[Sequence[str]]=None) -> None:
    p = argparse.ArgumentParser(description='Multi-subject Forrest Gump loader (Fig 12–13, Table 5).')
    p.add_argument('--subjects', nargs='+', default=list(FMRI_SUBJECTS), help='subject IDs (default: 15 participants with ses-movie)')
    p.add_argument('--download', action='store_true')
    p.add_argument('--extract-rois', action='store_true')
    p.add_argument('--method', choices=('auto', 'datalad', 'aws', 'https'), default='auto')
    p.add_argument('--plan-only', action='store_true')
    args = p.parse_args(argv)
    subjects = [subject_id(s) for s in args.subjects]
    if args.plan_only:
        print_download_plan(subjects)
        print(f'[multi] connectivity ROIs: {DEFAULT_MULTI_ROIS}')
        print(f'[multi] labels: {connectivity_roi_labels()}')
        return
    if args.download or not args.extract_rois:
        download_subjects_subset(subjects, method=args.method)
    if args.extract_rois:
        bundle = extract_all(subjects, method=args.method)
        print(f'[multi] cached ROI series for {len(bundle)} subjects')
        for sid, rois in list(bundle.items())[:2]:
            for roi, s in rois.items():
                print(f'  sub-{sid} ROI {roi:2d}  T={len(s.bold)}  std={s.bold.std():.3f}')
if __name__ == '__main__':
    main()
