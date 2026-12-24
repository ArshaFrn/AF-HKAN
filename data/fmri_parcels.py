from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.signal import butter, detrend, sosfiltfilt
from configs.common import FMRI_ATLAS_PATH, FMRI_BANDPASS, FMRI_CACHE_ROOT, FMRI_N_ROI, FMRI_N_T, FMRI_TR
from data.fmri_common import ROIS_CONNECTIVITY_SINGLE, ROIS_GEOMETRIC, ROIS_RECONSTRUCTION, ROIS_SCENE_TRANSITION, extract_roi_means, load_atlas, truncate_or_pad_t, zscore_1d
PARCEL_SEED = 42
CACHE_TAG_PARCELS = 'parcels57'
ROLE_JSON_SUFFIX = 'roles.json'

def lag1_ac(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64).ravel()
    if y.size < 3:
        return 0.0
    a = y[:-1] - y[:-1].mean()
    b = y[1:] - y[1:].mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if den < 1e-12:
        return 0.0
    return float((a * b).sum() / den)

def series_variance(y: np.ndarray) -> float:
    return float(np.var(np.asarray(y, dtype=np.float64)))

def _brain_mask(mean_vol: np.ndarray) -> np.ndarray:
    pos = mean_vol[np.isfinite(mean_vol) & (mean_vol > 0)]
    if pos.size < 100:
        thr = float(np.nanpercentile(mean_vol, 75))
    else:
        thr = float(np.percentile(pos, 25))
    return np.isfinite(mean_vol) & (mean_vol > thr)

def _bandpass(y: np.ndarray, tr: float=FMRI_TR, band: Tuple[float, float]=FMRI_BANDPASS) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64).ravel()
    y = detrend(y, type='linear')
    fs = 1.0 / tr
    lo, hi = band
    nyq = 0.5 * fs
    lo_n = max(lo / nyq, 0.0001)
    hi_n = min(hi / nyq, 0.99)
    if not 0.0 < lo_n < hi_n < 1.0:
        return y
    sos = butter(3, [lo_n, hi_n], btype='band', output='sos')
    try:
        return np.asarray(sosfiltfilt(sos, y), dtype=np.float64)
    except ValueError:
        return y

def spatial_kmeans_atlas(bold_4d: np.ndarray, n_roi: int=FMRI_N_ROI, seed: int=PARCEL_SEED) -> np.ndarray:
    mean_vol = np.nanmean(bold_4d, axis=-1)
    mask = _brain_mask(mean_vol)
    coords = np.argwhere(mask).astype(np.float64)
    if coords.shape[0] < n_roi:
        raise RuntimeError(f'brain mask has {coords.shape[0]} voxels; need >= {n_roi}')
    rng = np.random.default_rng(seed)
    n_fit = min(coords.shape[0], 25000)
    fit = coords if coords.shape[0] == n_fit else coords[rng.choice(coords.shape[0], n_fit, replace=False)]
    init = fit[rng.choice(fit.shape[0], n_roi, replace=False)]
    try:
        centroids, _ = kmeans2(fit, init, minit='matrix', iter=25, missing='warn')
    except TypeError:
        centroids, _ = kmeans2(fit, init, minit='matrix', iter=25)
    labels = np.zeros(coords.shape[0], dtype=np.int32)
    chunk = 8000
    for start in range(0, coords.shape[0], chunk):
        sl = coords[start:start + chunk]
        d2 = ((sl[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels[start:start + chunk] = d2.argmin(axis=1).astype(np.int32)
    atlas = np.zeros(mean_vol.shape, dtype=np.int16)
    atlas[mask] = labels + 1
    counts = np.bincount(atlas.ravel(), minlength=n_roi + 1)
    for k in range(1, n_roi + 1):
        if counts[k] > 0:
            continue
        donor = int(np.argmax(counts[1:])) + 1
        vox = np.argwhere(atlas == donor)
        atlas[tuple(vox[len(vox) // 2])] = k
        counts[donor] -= 1
        counts[k] += 1
    return atlas

def parcel_time_series(bold_4d: np.ndarray, atlas: np.ndarray, bandpass: bool=True, normalize: bool=False) -> Dict[int, np.ndarray]:
    bold = truncate_or_pad_t(bold_4d, FMRI_N_T)
    out: Dict[int, np.ndarray] = {}
    labels = sorted((int(v) for v in np.unique(atlas) if int(v) > 0))
    for roi in labels:
        mask = atlas == roi
        if not np.any(mask):
            continue
        ts = bold[mask].mean(axis=0)
        if bandpass:
            ts = _bandpass(ts)
        out[roi] = zscore_1d(ts) if normalize else np.asarray(ts, dtype=np.float64)
    return out

def extract_57_series(bold_4d: np.ndarray, atlas_path: Path=FMRI_ATLAS_PATH) -> Dict[int, np.ndarray]:
    if atlas_path.is_file():
        try:
            atlas = load_atlas(atlas_path)
            if atlas.shape == bold_4d.shape[:3]:
                print(f'[parcels] using ICA atlas {atlas_path}')
                labels = [int(v) for v in np.unique(atlas) if int(v) > 0][:FMRI_N_ROI]
                return extract_roi_means(bold_4d, atlas, labels, zscore=False)
            print(f'[parcels] atlas shape {atlas.shape} != BOLD {bold_4d.shape[:3]}; falling back to spatial k-means')
        except Exception as exc:
            print(f'[parcels] atlas unusable ({exc}); falling back to spatial k-means')
    print('[parcels] building 57 spatial parcels (k-means, seed=42) + 0.01-0.1 Hz bandpass')
    atlas = spatial_kmeans_atlas(bold_4d, n_roi=FMRI_N_ROI, seed=PARCEL_SEED)
    return parcel_time_series(bold_4d, atlas, bandpass=True, normalize=False)

def _take_unique(candidates: Iterable[int], used: set[int], n: int) -> List[int]:
    picked: List[int] = []
    for i in candidates:
        if i in used:
            continue
        picked.append(int(i))
        used.add(int(i))
        if len(picked) >= n:
            break
    return picked

def assign_paper_roles(series: Dict[int, np.ndarray]) -> Dict[int, int]:
    ids = [int(k) for k in series]
    ac = {i: lag1_ac(series[i]) for i in ids}
    var = {i: series_variance(series[i]) for i in ids}
    vmax = max(var.values()) if var else 1.0
    ids = [i for i in ids if var[i] > 0.001 * max(vmax, 1e-12)]
    if len(ids) < 12:
        ids = [int(k) for k in series]
    ac = {i: ac[i] for i in ids}
    var = {i: var[i] for i in ids}
    by_ac = sorted(ids, key=lambda i: ac[i])
    by_var = sorted(ids, key=lambda i: -var[i])
    n = len(by_var)
    high_v, mid_v, low_v = (by_var[:n // 3], by_var[n // 3:2 * n // 3], by_var[2 * n // 3:])
    used: set[int] = set()
    mapping: Dict[int, int] = {}
    mapping[24] = by_ac[max(0, n // 8)]
    mapping[12] = by_ac[n // 2]
    mapping[52] = by_ac[min(n - 1, 7 * n // 8)]
    used.update(mapping.values())
    picked36 = _take_unique(by_var, used, 1)
    mapping[36] = picked36[0] if picked36 else mapping[24]
    used.add(mapping[36])
    picked11 = _take_unique(by_var[max(n // 3, 0):], used, 1)
    mapping[11] = picked11[0] if picked11 else mapping[12]
    used.add(mapping[11])
    vis = _take_unique(sorted(high_v, key=lambda i: ac[i]), used, 1)
    mapping[48] = vis[0] if vis else by_var[1]
    used.add(mapping[48])
    assoc = _take_unique(sorted(mid_v, key=lambda i: abs(ac[i] - float(np.median(list(ac.values()))))), used, 2)
    if len(assoc) < 2:
        assoc += _take_unique(ids, used, 2 - len(assoc))
    mapping[9], mapping[15] = (assoc[0], assoc[1])
    used.update((mapping[9], mapping[15]))
    dmn = _take_unique(sorted(low_v, key=lambda i: -ac[i]), used, 2)
    if len(dmn) < 2:
        dmn += _take_unique(ids, used, 2 - len(dmn))
    mapping[54], mapping[1] = (dmn[0], dmn[1])
    used.update((mapping[54], mapping[1]))
    extra = _take_unique(sorted(low_v, key=lambda i: -ac[i]), used, 1)
    mapping[33] = extra[0] if extra else by_ac[-2]
    return {int(k): int(v) for k, v in mapping.items()}

def roles_path(subject: str, tag: str=CACHE_TAG_PARCELS) -> Path:
    return FMRI_CACHE_ROOT / f'sub-{subject}_{tag}_{ROLE_JSON_SUFFIX}'

def save_roles(subject: str, mapping: Dict[int, int], stats: Dict, tag: str=CACHE_TAG_PARCELS) -> Path:
    FMRI_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    path = roles_path(subject, tag)
    payload = {'paper_to_parcel': {str(k): int(v) for k, v in mapping.items()}, 'stats': stats}
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    return path

def load_roles(subject: str, tag: str=CACHE_TAG_PARCELS) -> Dict[int, int]:
    path = roles_path(subject, tag)
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding='utf-8'))
    return {int(k): int(v) for k, v in payload.get('paper_to_parcel', {}).items()}

def remap_paper_ids(series: Dict[int, np.ndarray], mapping: Dict[int, int]) -> Dict[int, np.ndarray]:
    out = dict(series)
    for paper_id, parcel_id in mapping.items():
        if parcel_id in series:
            out[int(paper_id)] = series[parcel_id]
    return out

def summarize_roles(series: Dict[int, np.ndarray], mapping: Dict[int, int]) -> Dict[str, dict]:
    stats = {}
    for paper_id, parcel_id in mapping.items():
        y = series.get(parcel_id)
        if y is None:
            continue
        stats[str(paper_id)] = {'parcel': int(parcel_id), 'lag1_ac': lag1_ac(y), 'var': series_variance(y)}
    return stats

def connectivity_sextet(series: Dict[int, np.ndarray], mapping: Optional[Dict[int, int]]=None) -> Dict[int, np.ndarray]:
    if mapping is None:
        mapping = assign_paper_roles(series)
    out = {}
    for paper_id in ROIS_CONNECTIVITY_SINGLE:
        src = mapping.get(int(paper_id), int(paper_id))
        if src in series:
            out[int(paper_id)] = series[src]
        elif int(paper_id) in series:
            out[int(paper_id)] = series[int(paper_id)]
    return out
PAPER_ROI_UNION: Tuple[int, ...] = tuple(sorted(set(ROIS_RECONSTRUCTION) | set(ROIS_SCENE_TRANSITION) | set(ROIS_CONNECTIVITY_SINGLE) | set(ROIS_GEOMETRIC)))
