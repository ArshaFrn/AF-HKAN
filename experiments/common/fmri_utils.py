from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
from scipy.signal import find_peaks, savgol_filter
from torch.optim.lr_scheduler import CosineAnnealingLR
from afhkan import AHKANRegressor
from configs.common import ADAM_BETAS, ADAM_EPS, BETA, FMRI_D_HIDDEN, FMRI_D_HIDDEN_CONN, FMRI_D_HIDDEN_SOTA, FMRI_EPOCHS_RECON, FMRI_EPOCHS_SOTA, FMRI_EVENT_K_THETA, FMRI_EVENT_MIN_TR_SCENE, FMRI_EVENT_MIN_TR_THETA, FMRI_FDR_Q, FMRI_G, FMRI_KERNEL, FMRI_LR, FMRI_LR_REST, FMRI_MODES, FMRI_N_T, FMRI_NUM_LAYERS, FMRI_PERMUTATIONS, FMRI_SG_POLY, FMRI_SG_WINDOW, FMRI_SIGMA, FMRI_SW_STEP, FMRI_SW_WINDOW, FMRI_TR, GRAD_CLIP, LAMBDA_ORDER, LAMBDA_REG, LAMBDA_SMOOTH, LR_OUTPUT, LR_POLY, device
from experiments.common.baselines import build_sota
from experiments.common.train_utils import metrics, set_seed
FMRI_SOTA = ('Sine-KAN', 'BSpline-KAN', 'Fourier-KAN', 'Wavelet-KAN', 'ReLU-KAN')
AHKAN_FMRI_MODELS = ('A-HKAN-r2', 'A-HKAN-r3')
AFHKAN_FMRI_MODELS = ('AF-HKAN-r2', 'AF-HKAN-r3')
ROI_AC_LABELS = {24: 'ROI 24 (Low AC)', 52: 'ROI 52 (High AC)', 12: 'ROI 12 (Interm.)'}
ROI_VAR_LABELS = {36: 'ROI 36 (High var)', 11: 'ROI 11 (Med var)', 12: 'ROI 12 (Low var)'}
CONN_SHORT = ('Vis1', 'Vis2', 'Asc1', 'Asc2', 'DMN1', 'DMN2')
TABLE5_PAIRS = ((1, 2, 'Vis2-Asc1'), (1, 3, 'Vis2-Asc2'), (1, 4, 'Vis2-DMN1'), (1, 5, 'Vis2-DMN2'), (2, 3, 'Asc1-Asc2'), (2, 4, 'Asc1-DMN1'), (2, 5, 'Asc1-DMN2'), (3, 4, 'Asc2-DMN1'), (3, 5, 'Asc2-DMN2'), (4, 5, 'DMN1-DMN2'))

@dataclass
class SeriesFit:
    model: nn.Module
    y_hat: np.ndarray
    history: List[float] = field(default_factory=list)
    theta: Optional[np.ndarray] = None
    rbar: Optional[np.ndarray] = None
    metrics: Dict[str, float] = field(default_factory=dict)

def time_unit(n: int=FMRI_N_T) -> np.ndarray:
    return np.linspace(0.0, 1.0, n, dtype=np.float64)

def time_sec(n: int=FMRI_N_T, tr: float=FMRI_TR) -> np.ndarray:
    return np.arange(n, dtype=np.float64) * tr

def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if den < 1e-12:
        return 0.0
    return float((a * b).sum() / den)

def fmri_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    out = metrics(pred, target)
    out['corr'] = pearson(pred, target)
    return out

def count_params(model: nn.Module) -> int:
    return int(sum((p.numel() for p in model.parameters() if p.requires_grad)))

def build_ahkan_fmri(max_order: int, seed: int, hidden: int=FMRI_D_HIDDEN, adaptive_order: bool=False, modes: int=FMRI_MODES, fractional_hilbert: bool=False, spectral_kernel: str='free', learnable_kernel_bandwidth: bool=False, learnable_coefficients: bool=True, use_pou_normalization: bool=True, activation: str='ahkan', top_j: Optional[int]=None, sigma_init: Optional[float]=None, clamp_full_window: bool=True, gamma_mode: str='free', grid_size: int=FMRI_G, spectral_transform: Optional[str]=None, mean_mode: str='default') -> AHKANRegressor:
    set_seed(seed)
    return AHKANRegressor(hidden_channels=hidden, num_layers=FMRI_NUM_LAYERS, modes=modes, grid_size=grid_size, max_order=max_order, top_j=grid_size if top_j is None else top_j, kernel_kind=FMRI_KERNEL, beta=BETA, sigma_init=FMRI_SIGMA if sigma_init is None else sigma_init, learnable_kernel_bandwidth=learnable_kernel_bandwidth, adaptive_order=adaptive_order, learnable_coefficients=learnable_coefficients, use_pou_normalization=use_pou_normalization, activation=activation, domain_min=0.0, domain_max=1.0, fractional_hilbert=fractional_hilbert, spectral_kernel=spectral_kernel, clamp_full_window=clamp_full_window, gamma_mode=gamma_mode, spectral_transform=spectral_transform, mean_mode=mean_mode).to(device())

def _tensors(y: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    y = np.asarray(y, dtype=np.float32).ravel()
    x = time_unit(len(y)).astype(np.float32)
    dev = device()
    return (torch.tensor(x, device=dev), torch.tensor(y, device=dev))

def _fit_adam(model: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int, optimizer: torch.optim.Optimizer, use_reg: bool) -> List[float]:
    sched = CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    history: List[float] = []
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        mse = torch.mean((pred - y) ** 2)
        loss = mse
        if use_reg and hasattr(model, 'regularization_loss'):
            loss = mse + LAMBDA_REG * model.regularization_loss(LAMBDA_ORDER, LAMBDA_SMOOTH)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        if all((p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())):
            optimizer.step()
        sched.step()
        history.append(float(mse.detach().item()))
    return history

@torch.no_grad()
def _eval_series(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> SeriesFit:
    model.eval()
    y_hat = model(x).detach().cpu().numpy()
    theta = None
    rbar = None
    if hasattr(model, 'pou_weighted_theta'):
        th = model.pou_weighted_theta()
        if th is not None:
            theta = th[0].detach().cpu().numpy() if th.dim() == 3 else th.detach().cpu().numpy()
    if hasattr(model, 'spatial_effective_order'):
        rb = model.spatial_effective_order()
        if rb is not None:
            rbar = rb[0].detach().cpu().numpy() if rb.dim() == 2 else rb.detach().cpu().numpy()
    y_np = y.detach().cpu().numpy()
    return SeriesFit(model=model, y_hat=np.asarray(y_hat, dtype=np.float64).ravel(), theta=theta, rbar=rbar, metrics=fmri_metrics(y_hat, y_np))

def _ahkan_fmri_adam(model: nn.Module) -> torch.optim.Optimizer:
    if hasattr(model, 'parameter_groups'):
        poly, output, rest = model.parameter_groups()
        groups = []
        if poly:
            groups.append({'params': poly, 'lr': LR_POLY})
        if output:
            groups.append({'params': output, 'lr': LR_OUTPUT})
        if rest:
            groups.append({'params': rest, 'lr': FMRI_LR_REST})
        if groups:
            return torch.optim.Adam(groups, betas=ADAM_BETAS, eps=ADAM_EPS)
    return torch.optim.Adam(model.parameters(), lr=FMRI_LR, betas=ADAM_BETAS, eps=ADAM_EPS)

def train_ahkan_series(y: np.ndarray, seed: int, max_order: int=2, hidden: int=FMRI_D_HIDDEN, epochs: int=FMRI_EPOCHS_RECON, adaptive_order: bool=False, dual_lr: bool=True, fractional_hilbert: bool=False, clamp_full_window: bool=True, gamma_mode: str='free', grid_size: int=FMRI_G, spectral_transform: Optional[str]=None, mean_mode: str='default') -> SeriesFit:
    model = build_ahkan_fmri(max_order, seed, hidden=hidden, adaptive_order=adaptive_order, fractional_hilbert=fractional_hilbert, clamp_full_window=clamp_full_window, gamma_mode=gamma_mode, grid_size=grid_size, spectral_transform=spectral_transform, mean_mode=mean_mode)
    x, yt = _tensors(y)
    opt = _ahkan_fmri_adam(model) if dual_lr else torch.optim.Adam(model.parameters(), lr=FMRI_LR, betas=ADAM_BETAS, eps=ADAM_EPS)
    history = _fit_adam(model, x, yt, epochs, opt, use_reg=True)
    fit = _eval_series(model, x, yt)
    fit.history = history
    print(f"    {('AF-HKAN' if fractional_hilbert else 'A-HKAN')}-r{max_order} seed={seed}  epochs={epochs}  mse={fit.metrics['mse']:.4f}  corr={fit.metrics['corr']:.3f}  r2={fit.metrics['r2']:.3f}")
    return fit

def train_sota_series(name: str, y: np.ndarray, seed: int, hidden: int=FMRI_D_HIDDEN_SOTA, grid: int=FMRI_G, epochs: int=FMRI_EPOCHS_RECON) -> SeriesFit:
    model = build_sota(name, seed, hidden=hidden, grid=grid, domain=(0.0, 1.0))
    x, yt = _tensors(y)
    opt = torch.optim.Adam(model.parameters(), lr=FMRI_LR, betas=ADAM_BETAS, eps=ADAM_EPS)
    history = _fit_adam(model, x, yt, epochs, opt, use_reg=False)
    fit = _eval_series(model, x, yt)
    fit.history = history
    return fit

def train_named(name: str, y: np.ndarray, seed: int, epochs: int=FMRI_EPOCHS_RECON, hidden_ahkan: int=FMRI_D_HIDDEN, dual_lr: bool=True) -> SeriesFit:
    if name == 'A-HKAN-r2':
        return train_ahkan_series(y, seed, max_order=2, hidden=hidden_ahkan, epochs=epochs, dual_lr=dual_lr)
    if name == 'A-HKAN-r3':
        return train_ahkan_series(y, seed, max_order=3, hidden=hidden_ahkan, epochs=epochs, dual_lr=dual_lr)
    if name == 'AF-HKAN-r2':
        return train_ahkan_series(y, seed, max_order=2, hidden=hidden_ahkan, epochs=epochs, dual_lr=dual_lr, fractional_hilbert=True)
    if name == 'AF-HKAN-r3':
        return train_ahkan_series(y, seed, max_order=3, hidden=hidden_ahkan, epochs=epochs, dual_lr=dual_lr, fractional_hilbert=True)
    sota_epochs = FMRI_EPOCHS_SOTA if epochs == FMRI_EPOCHS_RECON else epochs
    return train_sota_series(name, y, seed, epochs=sota_epochs)

def theta_curves(fit: SeriesFit) -> Tuple[np.ndarray, np.ndarray]:
    if fit.theta is None or fit.theta.shape[-1] < 3:
        t = len(fit.y_hat)
        return (np.zeros(t), np.zeros(t))
    return (np.asarray(fit.theta[:, 1], dtype=float), np.asarray(fit.theta[:, 2], dtype=float))

def detect_events(theta1: np.ndarray, k: float=FMRI_EVENT_K_THETA, min_tr: int=FMRI_EVENT_MIN_TR_THETA) -> Tuple[np.ndarray, float]:
    mag = np.abs(np.asarray(theta1, dtype=float))
    mag_s = gaussian_smooth_1d(mag, fwhm_s=6.0)
    sigma = float(mag_s.std()) if mag_s.size else 0.0
    thr = k * sigma
    if sigma < 1e-12:
        return (np.array([], dtype=int), thr)
    peaks, props = find_peaks(mag_s, prominence=max(thr, 1e-08), distance=max(min_tr, 1))
    if peaks.size == 0:
        peaks, _ = find_peaks(mag_s, distance=max(min_tr, 1))
        if peaks.size:
            order = np.argsort(-mag_s[peaks])
            peaks = np.sort(peaks[order[:4]])
    elif peaks.size > 8:
        order = np.argsort(-props['prominences'])
        peaks = np.sort(peaks[order[:8]])
    return (np.asarray(peaks, dtype=int), thr)

def event_stats(events: np.ndarray, theta1: np.ndarray, theta2: np.ndarray, tr: float=FMRI_TR) -> Dict[str, float]:
    ev = np.asarray(events, dtype=int)
    n = int(ev.size)
    if n >= 2:
        iei = np.diff(ev.astype(float)) * tr
        iei_mean, iei_std = (float(iei.mean()), float(iei.std()))
    else:
        iei_mean, iei_std = (float('nan'), float('nan'))
    width = float('nan')
    if n:
        mag = np.abs(theta1)
        sigma = mag.std() + 1e-12
        half = 0.5 * (FMRI_EVENT_K_THETA * sigma)
        widths = []
        for t0 in ev:
            lo = t0
            hi = t0
            while lo > 0 and mag[lo] > half:
                lo -= 1
            while hi < len(mag) - 1 and mag[hi] > half:
                hi += 1
            widths.append((hi - lo) * tr)
        width = float(np.mean(widths))
    pos = int(np.sum(theta2[ev] > 0)) if n else 0
    neg = n - pos
    duration_min = len(theta1) * tr / 60.0
    return {'n_events': n, 'iei_mean': iei_mean, 'iei_std': iei_std, 'width': width, 'theta2_pos': pos, 'theta2_neg': neg, 'rate_per_min': n / duration_min if duration_min > 0 else 0.0, 'times_s': (ev.astype(float) * tr).tolist()}

def sliding_window_corr(a: np.ndarray, b: np.ndarray, window: int=FMRI_SW_WINDOW, step: int=FMRI_SW_STEP) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    n = min(len(a), len(b))
    rs = []
    for start in range(0, n - window + 1, step):
        rs.append(pearson(a[start:start + window], b[start:start + window]))
    return float(np.mean(rs)) if rs else pearson(a, b)

def savgol_second(y: np.ndarray, tr: float=FMRI_TR) -> np.ndarray:
    y = np.asarray(y, dtype=float).ravel()
    win = FMRI_SG_WINDOW if FMRI_SG_WINDOW % 2 == 1 else FMRI_SG_WINDOW + 1
    n = len(y)
    if n % 2 == 0:
        n -= 1
    win = min(win, max(n, FMRI_SG_POLY + 3))
    if win % 2 == 0:
        win += 1
    win = max(win, FMRI_SG_POLY + 3)
    if win % 2 == 0:
        win += 1
    win = min(win, n if n % 2 == 1 else n - 1)
    return savgol_filter(y, window_length=win, polyorder=FMRI_SG_POLY, deriv=2, delta=tr)

def pair_matrix(series: Sequence[np.ndarray], fn) -> np.ndarray:
    n = len(series)
    M = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            r = float(fn(series[i], series[j]))
            M[i, j] = M[j, i] = r
    return M

def phase_randomize(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = np.asarray(x, dtype=float).ravel()
    spec = np.fft.rfft(x)
    mag = np.abs(spec)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=mag.shape)
    phase[0] = 0.0
    if x.size % 2 == 0:
        phase[-1] = 0.0
    return np.fft.irfft(mag * np.exp(1j * phase), n=x.size)

def permutation_p(a: np.ndarray, b: np.ndarray, observed: float, n_perm: int=FMRI_PERMUTATIONS, seed: int=0) -> float:
    rng = np.random.default_rng(seed)
    count = 1
    for i in range(n_perm):
        null = pearson(a, phase_randomize(b, rng))
        if abs(null) >= abs(observed):
            count += 1
    return count / (n_perm + 1)

def bh_fdr(pvalues: Sequence[float], q: float=FMRI_FDR_Q) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    thresh = q * (np.arange(1, n + 1) / n)
    hit = ranked <= thresh
    reject = np.zeros(n, dtype=bool)
    if np.any(hit):
        kmax = int(np.max(np.where(hit)[0]))
        reject[order[:kmax + 1]] = True
    return reject

def gaussian_smooth_1d(y: np.ndarray, fwhm_s: float, tr: float=FMRI_TR) -> np.ndarray:
    y = np.asarray(y, dtype=float).ravel()
    if fwhm_s <= 0:
        return y.copy()
    sigma = fwhm_s / (2.0 * np.sqrt(2.0 * np.log(2.0))) / tr
    radius = max(int(np.ceil(4 * sigma)), 1)
    t = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-0.5 * (t / sigma) ** 2)
    k /= k.sum()
    return np.convolve(y, k, mode='same')

def instantaneous_order(theta: np.ndarray) -> np.ndarray:
    th = np.asarray(theta, dtype=float)
    if th.ndim == 1:
        th = th[None, :]
    w = np.abs(th)
    w = w / (w.sum(axis=-1, keepdims=True) + 1e-12)
    deg = np.arange(w.shape[-1], dtype=float)
    return (w * deg).sum(axis=-1)

def quadratic_dominance(theta1: np.ndarray, theta2: np.ndarray) -> float:
    t1 = np.abs(np.asarray(theta1, dtype=float))
    t2 = np.abs(np.asarray(theta2, dtype=float))
    if t1.size == 0:
        return 0.0
    return float(np.mean(t2 > t1))
