from __future__ import annotations
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from configs.common import FMRI_ATLAS_PATH, FMRI_CACHE_ROOT, FMRI_DATA_ROOT, FMRI_N_ROI, FMRI_N_T, FMRI_RUN, FMRI_SESSION, FMRI_SUBJECT_DEFAULT, FMRI_SUBJECTS, FMRI_TASK, FMRI_TR, OPENNEURO_DATASET, OPENNEURO_VERSION, ROOT
ROIS_RECONSTRUCTION = (24, 52, 12)
ROIS_SCENE_TRANSITION = (36, 11, 12)
ROIS_CONNECTIVITY_SINGLE = (48, 24, 9, 15, 54, 1)
CONNECTIVITY_GROUP_LABELS = ('Visual_1', 'Visual_2', 'Assoc_1', 'Assoc_2', 'DMN_1', 'DMN_2')
ROIS_GEOMETRIC = (48, 15, 33)
ROIS_SINGLE_SUBJECT_UNION = tuple(sorted(set(ROIS_RECONSTRUCTION) | set(ROIS_SCENE_TRANSITION) | set(ROIS_CONNECTIVITY_SINGLE) | set(ROIS_GEOMETRIC)))

@dataclass(frozen=True)
class SubjectRunFiles:
    subject: str
    bold: Path
    bold_json: Path
    events: Path
    physio: Path

@dataclass
class ROISeries:
    subject: str
    roi: int
    bold: np.ndarray
    time: np.ndarray
    time_unit: np.ndarray

def subject_id(subject: str | int) -> str:
    s = str(subject).replace('sub-', '')
    return f'{int(s):02d}'

def subject_label(subject: str | int) -> str:
    return f'sub-{subject_id(subject)}'

def run1_relpaths(subject: str | int) -> Dict[str, str]:
    sid = subject_id(subject)
    stem = f'sub-{sid}/ses-{FMRI_SESSION}/func/sub-{sid}_ses-{FMRI_SESSION}_task-{FMRI_TASK}_run-{FMRI_RUN}'
    return {'bold': f'{stem}_bold.nii.gz', 'bold_json': f'{stem}_bold.json', 'events': f'{stem}_events.tsv', 'physio': f'{stem}_recording-eyegaze_physio.tsv.gz'}

def run1_files(subject: str | int, root: Path=FMRI_DATA_ROOT) -> SubjectRunFiles:
    rel = run1_relpaths(subject)
    return SubjectRunFiles(subject=subject_id(subject), bold=root / rel['bold'], bold_json=root / rel['bold_json'], events=root / rel['events'], physio=root / rel['physio'])

def ensure_dirs() -> None:
    FMRI_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    FMRI_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    FMRI_ATLAS_PATH.parent.mkdir(parents=True, exist_ok=True)

def _which(cmd: str) -> Optional[str]:
    return shutil.which(cmd)

def _run(cmd: Sequence[str], cwd: Optional[Path]=None) -> None:
    print('+', ' '.join((str(c) for c in cmd)))
    subprocess.run(list(cmd), cwd=str(cwd) if cwd else None, check=True)

def install_datalad_dataset(root: Path=FMRI_DATA_ROOT) -> Path:
    ensure_dirs()
    marker = root / '.datalad'
    if marker.is_dir() or (root / 'dataset_description.json').is_file():
        print(f'[fmri] dataset already present at {root}')
        return root
    if not _which('datalad'):
        raise RuntimeError('datalad is not on PATH. Install with `pip install datalad` or download files via --method aws (unsigned S3).')
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists() and (not any(root.iterdir())):
        root.rmdir()
    _run(['datalad', 'install', '-s', f'///openneuro/{OPENNEURO_DATASET}', str(root)], cwd=ROOT)
    return root

def datalad_get_subjects(subjects: Sequence[str | int], root: Path=FMRI_DATA_ROOT, include_sidecars: bool=False) -> List[SubjectRunFiles]:
    install_datalad_dataset(root)
    files: List[SubjectRunFiles] = []
    paths: List[str] = []
    for sub in subjects:
        fr = run1_files(sub, root)
        files.append(fr)
        paths.append(str(fr.bold.relative_to(root)).replace('\\', '/'))
        if include_sidecars:
            for p in (fr.bold_json, fr.events, fr.physio):
                paths.append(str(p.relative_to(root)).replace('\\', '/'))
    _run(['datalad', 'get', *paths], cwd=root)
    return files

def _s3_uri(relpath: str) -> str:
    return f"s3://openneuro.org/{OPENNEURO_DATASET}/{relpath.replace(chr(92), '/')}"

def _https_url(relpath: str) -> str:
    rel = relpath.replace(chr(92), '/')
    return f'https://s3.amazonaws.com/openneuro.org/{OPENNEURO_DATASET}/{rel}'

def https_get_subjects(subjects: Sequence[str | int], root: Path=FMRI_DATA_ROOT, include_sidecars: bool=False) -> List[SubjectRunFiles]:
    ensure_dirs()
    out: List[SubjectRunFiles] = []
    for sub in subjects:
        fr = run1_files(sub, root)
        out.append(fr)
        targets = [fr.bold]
        if include_sidecars:
            targets.append(fr.bold_json)
        for local in targets:
            local.parent.mkdir(parents=True, exist_ok=True)
            if local.is_file() and local.stat().st_size > 0:
                print(f'[fmri] exists {local}')
                continue
            rel = str(local.relative_to(root)).replace('\\', '/')
            url = _https_url(rel)
            temporary = local.with_name(local.name + '.part')
            print(f'[fmri] downloading {url}')
            for attempt in range(1, 4):
                try:
                    urllib.request.urlretrieve(url, temporary)
                    os.replace(temporary, local)
                    break
                except urllib.error.HTTPError as exc:
                    temporary.unlink(missing_ok=True)
                    if exc.code == 404:
                        raise FileNotFoundError(f'OpenNeuro has no run-1 ses-movie BOLD for sub-{fr.subject}: {url}') from exc
                    if attempt == 3:
                        raise
                    print(f'[fmri] HTTP {exc.code}; retrying ({attempt}/3) ...')
                    time.sleep(2 ** attempt)
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    temporary.unlink(missing_ok=True)
                    if attempt == 3:
                        raise
                    print(f'[fmri] connection interrupted; retrying ({attempt}/3) ...')
                    time.sleep(2 ** attempt)
    return out

def aws_get_subjects(subjects: Sequence[str | int], root: Path=FMRI_DATA_ROOT, include_sidecars: bool=False) -> List[SubjectRunFiles]:
    if not _which('aws'):
        raise RuntimeError('AWS CLI not found. Install it or use --method datalad.')
    ensure_dirs()
    out: List[SubjectRunFiles] = []
    for sub in subjects:
        fr = run1_files(sub, root)
        out.append(fr)
        targets = [fr.bold]
        if include_sidecars:
            targets.extend([fr.bold_json, fr.events, fr.physio])
        for local in targets:
            local.parent.mkdir(parents=True, exist_ok=True)
            if local.is_file() and local.stat().st_size > 0:
                print(f'[fmri] exists {local}')
                continue
            rel = str(local.relative_to(root)).replace('\\', '/')
            _run(['aws', 's3', 'cp', '--no-sign-request', _s3_uri(rel), str(local)])
    return out

def download_subjects(subjects: Sequence[str | int], method: str='auto', root: Path=FMRI_DATA_ROOT, include_sidecars: bool=False) -> List[SubjectRunFiles]:
    method = method.lower().strip()
    if method == 'auto':
        if _which('datalad'):
            method = 'datalad'
        elif _which('aws'):
            method = 'aws'
        else:
            method = 'https'
    if method == 'datalad':
        return datalad_get_subjects(subjects, root=root, include_sidecars=include_sidecars)
    if method == 'aws':
        return aws_get_subjects(subjects, root=root, include_sidecars=include_sidecars)
    if method == 'https':
        return https_get_subjects(subjects, root=root, include_sidecars=include_sidecars)
    raise ValueError(f"Unknown download method {method!r}; use 'datalad', 'aws', 'https', or 'auto'.")

def missing_bold(subjects: Sequence[str | int], root: Path=FMRI_DATA_ROOT) -> List[str]:
    miss = []
    for sub in subjects:
        fr = run1_files(sub, root)
        if not fr.bold.is_file() or fr.bold.stat().st_size == 0:
            miss.append(subject_id(sub))
    return miss

def load_bold_nifti(path: Path) -> Tuple[np.ndarray, Dict]:
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ImportError('nibabel is required to read BOLD volumes: pip install nibabel') from exc
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj, dtype=np.float64)
    meta = {'affine': np.asarray(img.affine), 'header': dict(img.header), 'shape': data.shape}
    return (data, meta)

def load_bold_json(path: Path) -> Dict:
    if not path.is_file():
        return {}
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)

def time_axes(n_t: int=FMRI_N_T, tr: float=FMRI_TR) -> Tuple[np.ndarray, np.ndarray]:
    t = np.arange(n_t, dtype=np.float64) * tr
    u = np.linspace(0.0, 1.0, n_t, dtype=np.float64)
    return (t, u)

def zscore_1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    mu = x.mean()
    sd = x.std()
    if sd < 1e-12:
        return x - mu
    return (x - mu) / sd

def truncate_or_pad_t(x: np.ndarray, n_t: int=FMRI_N_T) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] == n_t:
        return x
    if x.shape[-1] > n_t:
        return x[..., :n_t]
    pad_width = [(0, 0)] * (x.ndim - 1) + [(0, n_t - x.shape[-1])]
    return np.pad(x, pad_width, mode='edge')

def extract_roi_means(bold_4d: np.ndarray, atlas_3d: np.ndarray, roi_ids: Sequence[int], zscore: bool=True) -> Dict[int, np.ndarray]:
    if bold_4d.ndim != 4:
        raise ValueError(f'expected 4D BOLD, got shape {bold_4d.shape}')
    if atlas_3d.shape != bold_4d.shape[:3]:
        raise ValueError(f'atlas shape {atlas_3d.shape} does not match BOLD spatial shape {bold_4d.shape[:3]}')
    atlas = np.asarray(atlas_3d)
    bold = truncate_or_pad_t(bold_4d, FMRI_N_T)
    out: Dict[int, np.ndarray] = {}
    for roi in roi_ids:
        mask = atlas == int(roi)
        if not np.any(mask):
            raise KeyError(f'ROI {roi} has no voxels in atlas {FMRI_ATLAS_PATH}')
        series = bold[mask].mean(axis=0)
        out[int(roi)] = zscore_1d(series) if zscore else np.asarray(series, dtype=np.float64)
    return out

def load_atlas(path: Path=FMRI_ATLAS_PATH) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f'Missing 57-ROI ICA atlas at {path}.\nThe AHKAN paper uses an ICA-derived 57-region atlas that is not shipped inside OpenNeuro ds000113.  Place a label NIfTI (integer ROIs 1..57, same space as the BOLD you will extract from) at:\n  {path}\nUntil then you can still download BOLD volumes with the loaders.')
    data, _ = load_bold_nifti(path)
    if data.ndim == 4:
        data = data[..., 0]
    return np.asarray(data)

def cache_path(subject: str | int, tag: str='rois') -> Path:
    return FMRI_CACHE_ROOT / f'sub-{subject_id(subject)}_{tag}.npz'

def save_roi_cache(subject: str | int, series: Dict[int, np.ndarray], tag: str='rois', raw_var: dict | None=None) -> Path:
    ensure_dirs()
    path = cache_path(subject, tag)
    payload = {f'roi_{k}': np.asarray(v, dtype=np.float64) for k, v in series.items()}
    ids = np.asarray(sorted(series.keys()), dtype=np.int32)
    payload['roi_ids'] = ids
    payload['tr'] = np.asarray([FMRI_TR], dtype=np.float64)
    payload['n_t'] = np.asarray([FMRI_N_T], dtype=np.int32)
    if raw_var is not None:
        payload['raw_var'] = np.asarray([float(raw_var.get(int(i), np.nan)) for i in ids], dtype=np.float64)
    np.savez_compressed(path, **payload)
    print(f'[fmri] wrote ROI cache {path}')
    return path

def load_roi_cache(subject: str | int, tag: str='rois') -> Dict[int, np.ndarray]:
    path = cache_path(subject, tag)
    if not path.is_file():
        raise FileNotFoundError(path)
    z = np.load(path)
    ids = [int(i) for i in z['roi_ids']]
    return {i: z[f'roi_{i}'] for i in ids}

def make_roi_series(subject: str | int, roi: int, bold_1d: np.ndarray) -> ROISeries:
    y = zscore_1d(truncate_or_pad_t(bold_1d, FMRI_N_T))
    t, u = time_axes(len(y), FMRI_TR)
    return ROISeries(subject=subject_id(subject), roi=int(roi), bold=y, time=t, time_unit=u)

def print_download_plan(subjects: Sequence[str | int]) -> None:
    print(f'[fmri] OpenNeuro {OPENNEURO_DATASET} v{OPENNEURO_VERSION}')
    print(f'[fmri] local root: {FMRI_DATA_ROOT}')
    print(f'[fmri] subjects ({len(list(subjects))}): ' + ', '.join((subject_id(s) for s in subjects)))
    print('[fmri] required file per subject (run-1 only):')
    rel = run1_relpaths(FMRI_SUBJECT_DEFAULT)['bold']
    print(f"         {'bold':10s}  {rel}")
    print('[fmri] JSON/events/eye-gaze sidecars are not downloaded (unused here).')
    print('[fmri] NOT downloaded: other runs, T1/T2/DTI, 7T ses-forrestgump, phantoms, etc.')

def _cli_download(subjects: Sequence[str], method: str) -> None:
    print_download_plan(subjects)
    files = download_subjects(subjects, method=method)
    for fr in files:
        ok = fr.bold.is_file() and fr.bold.stat().st_size > 0
        print(f"  sub-{fr.subject}  bold={('OK' if ok else 'MISSING')}  {fr.bold}")
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Shared fMRI download helper (run-1 only).')
    p.add_argument('--subjects', nargs='+', default=[FMRI_SUBJECT_DEFAULT])
    p.add_argument('--method', choices=('auto', 'datalad', 'aws', 'https'), default='auto')
    p.add_argument('--plan-only', action='store_true', help='print paths without downloading')
    args = p.parse_args()
    if args.plan_only:
        print_download_plan(args.subjects)
    else:
        _cli_download(args.subjects, args.method)
