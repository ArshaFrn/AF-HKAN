from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from afhkan import AHKAN2DRegressor, AHKANRegressor
from afhkan.layers.adaptive_kan import AdaptiveKANActivation
from configs.common import ADAM_BETAS, ADAM_EPS, BETA, D_HIDDEN, DOMAIN, DOMAIN_2D, EPOCHS, FD_COORD_BATCH, FD_EPS, FD_MOMENTUM, G, GRAD_CLIP, KERNEL, KERNEL_SIGMA, LAMBDA_ORDER, LAMBDA_REG, LAMBDA_SMOOTH, LR_OUTPUT, LR_POLY, LR_REST, MODES, N_2D, N_AHKAN_GRID, N_PLOT, N_PLOT_2D, N_TEST, N_TRAIN, NOISE_STD, NOISE_STD_2D, NUM_LAYERS, SIGMA, device

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

@dataclass
class RegressionData:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    x_plot: torch.Tensor
    y_plot: torch.Tensor

def make_data(fn: Callable[[np.ndarray], np.ndarray], seed: int) -> RegressionData:
    rng = np.random.default_rng(seed)
    lo, hi = DOMAIN
    x_train = rng.uniform(lo, hi, size=N_TRAIN)
    y_train = fn(x_train) + rng.normal(0.0, NOISE_STD, size=N_TRAIN)
    x_test = rng.uniform(lo, hi, size=N_TEST)
    y_test = fn(x_test)
    x_plot = np.linspace(lo, hi, N_PLOT)
    y_plot = fn(x_plot)
    dev = device()
    to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    return RegressionData(x_train=to_t(x_train), y_train=to_t(y_train), x_test=to_t(x_test), y_test=to_t(y_test), x_plot=to_t(x_plot), y_plot=to_t(y_plot))

def _np(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()

def _interp1d(x_src: np.ndarray, y_src: np.ndarray, x_dst: np.ndarray) -> np.ndarray:
    order = np.argsort(x_src)
    return np.interp(x_dst, x_src[order], y_src[order])

def ahkan_train_grid(data: RegressionData) -> tuple[torch.Tensor, torch.Tensor]:
    lo, hi = DOMAIN
    x_g = np.linspace(lo, hi, N_AHKAN_GRID)
    y_g = _interp1d(_np(data.x_train), _np(data.y_train), x_g)
    dev = data.x_train.device
    return (torch.tensor(x_g, dtype=torch.float32, device=dev), torch.tensor(y_g, dtype=torch.float32, device=dev))

def ahkan_predict(model: nn.Module, x_query: torch.Tensor) -> torch.Tensor:
    lo, hi = DOMAIN
    x_g = torch.linspace(lo, hi, N_AHKAN_GRID, device=x_query.device, dtype=x_query.dtype)
    y_g = model(x_g)
    y_q = _interp1d(_np(x_g), _np(y_g), _np(x_query))
    return torch.tensor(y_q, dtype=x_query.dtype, device=x_query.device)

def metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64).ravel()
    target = np.asarray(target, dtype=np.float64).ravel()
    mse = float(np.mean((pred - target) ** 2))
    mae = float(np.mean(np.abs(pred - target)))
    ss_res = float(np.sum((pred - target) ** 2))
    ss_tot = float(np.sum((target - target.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return {'mse': mse, 'mae': mae, 'r2': r2}

def build_ahkan(max_order: int, adaptive_order: bool, seed: int, kernel_kind: Optional[str]=None, sigma_init: Optional[float]=None, fractional_hilbert: bool=False, spectral_kernel: str='free', learnable_coefficients: bool=True, use_pou_normalization: bool=True, learnable_kernel_bandwidth: bool=False, clamp_full_window: bool=True, gamma_mode: str='free', hidden_channels: int=D_HIDDEN, grid_size: int=G, modes: int=MODES, spectral_transform: Optional[str]=None, mean_mode: str='default') -> AHKANRegressor:
    set_seed(seed)
    kind = KERNEL if kernel_kind is None else kernel_kind
    sigma = SIGMA if sigma_init is None else sigma_init
    if sigma_init is None and kind in KERNEL_SIGMA:
        sigma = KERNEL_SIGMA[kind]
    model = AHKANRegressor(hidden_channels=hidden_channels, num_layers=NUM_LAYERS, modes=modes, grid_size=grid_size, max_order=max_order, top_j=grid_size, kernel_kind=kind, beta=BETA, sigma_init=sigma, learnable_kernel_bandwidth=learnable_kernel_bandwidth, adaptive_order=adaptive_order, learnable_coefficients=learnable_coefficients, use_pou_normalization=use_pou_normalization, domain_min=DOMAIN[0], domain_max=DOMAIN[1], fractional_hilbert=fractional_hilbert, spectral_kernel=spectral_kernel, clamp_full_window=clamp_full_window, gamma_mode=gamma_mode, spectral_transform=spectral_transform, mean_mode=mean_mode)
    return model.to(device())

def _optimizer(model: nn.Module) -> torch.optim.Optimizer:
    poly, output, rest = model.parameter_groups()
    groups = []
    if poly:
        groups.append({'params': poly, 'lr': LR_POLY})
    if output:
        groups.append({'params': output, 'lr': LR_OUTPUT})
    if rest:
        groups.append({'params': rest, 'lr': LR_POLY})
    return torch.optim.Adam(groups, betas=ADAM_BETAS, eps=ADAM_EPS)

@dataclass
class TrainResult:
    model: nn.Module
    history_rbar: List[float] = field(default_factory=list)
    history_loss: List[float] = field(default_factory=list)
    test_metrics: Dict[str, float] = field(default_factory=dict)
    y_plot: Optional[np.ndarray] = None
    y_test: Optional[np.ndarray] = None
    spatial_rbar: Optional[np.ndarray] = None
    snapshots: Optional[list] = None

def train_ahkan(fn: Callable[[np.ndarray], np.ndarray], seed: int, max_order: int, adaptive_order: bool, epochs: int=EPOCHS, record_order: bool=False, kernel_kind: Optional[str]=None, sigma_init: Optional[float]=None, fractional_hilbert: bool=False) -> TrainResult:
    data = make_data(fn, seed)
    model = build_ahkan(max_order, adaptive_order, seed, kernel_kind=kernel_kind, sigma_init=sigma_init, fractional_hilbert=fractional_hilbert)
    return _fit_ahkan(model, data, epochs, record_order=record_order)

def _lerp_to(x_src: torch.Tensor, y_src: torch.Tensor, x_dst: torch.Tensor) -> torch.Tensor:
    x_dst = x_dst.clamp(x_src[0], x_src[-1])
    idx = torch.searchsorted(x_src, x_dst).clamp(1, x_src.numel() - 1)
    x0, x1 = (x_src[idx - 1], x_src[idx])
    y0, y1 = (y_src[idx - 1], y_src[idx])
    t = (x_dst - x0) / (x1 - x0).clamp_min(1e-08)
    return y0 + t * (y1 - y0)

def _fit_ahkan(model: AHKANRegressor, data: RegressionData, epochs: int, record_order: bool=False) -> TrainResult:
    lo, hi = DOMAIN
    x_g = torch.linspace(lo, hi, N_AHKAN_GRID, device=data.x_train.device, dtype=data.x_train.dtype)
    opt = _optimizer(model)
    result = TrainResult(model=model)
    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        pred_g = model(x_g)
        pred = _lerp_to(x_g, pred_g, data.x_train)
        mse = torch.mean((pred - data.y_train) ** 2)
        reg = model.regularization_loss(LAMBDA_ORDER, LAMBDA_SMOOTH)
        loss = mse + LAMBDA_REG * reg
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        if all((p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())):
            opt.step()
        result.history_loss.append(float(loss.item()))
        if record_order:
            result.history_rbar.append(model.mean_effective_order())
    model.eval()
    with torch.no_grad():
        y_test = ahkan_predict(model, data.x_test).cpu().numpy()
        y_plot = ahkan_predict(model, data.x_plot).cpu().numpy()
        _ = model(data.x_plot)
        spatial = model.spatial_effective_order()
    result.y_test = y_test
    result.y_plot = y_plot
    result.spatial_rbar = None if spatial is None else spatial.cpu().numpy().ravel()
    result.test_metrics = metrics(y_test, data.y_test.cpu().numpy())
    if record_order:
        result.snapshots = model.order_snapshots()
    return result

def make_data_2d(fn: Callable[[np.ndarray, np.ndarray], np.ndarray], seed: int, n: int=N_2D) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    set_seed(seed)
    lo, hi = DOMAIN_2D
    axis = np.linspace(lo, hi, n)
    x1, x2 = np.meshgrid(axis, axis, indexing='xy')
    y_true = fn(x1, x2)
    rng = np.random.default_rng(seed)
    y_train = y_true + rng.normal(0.0, NOISE_STD_2D, size=y_true.shape)
    dev = device()
    to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    return (to_t(x1), to_t(x2), to_t(y_train), to_t(y_true), to_t(axis))

def train_ahkan_2d(fn: Callable[[np.ndarray, np.ndarray], np.ndarray], seed: int, max_order: int=2, epochs: int=EPOCHS, kernel_kind: Optional[str]=None, sigma_init: Optional[float]=None, fractional_hilbert: bool=False) -> TrainResult:
    x1, x2, y_train, y_true, _ = make_data_2d(fn, seed)
    set_seed(seed)
    kind = KERNEL if kernel_kind is None else kernel_kind
    sigma = SIGMA if sigma_init is None else sigma_init
    if sigma_init is None and kind in KERNEL_SIGMA:
        sigma = KERNEL_SIGMA[kind]
    model = AHKAN2DRegressor(hidden_channels=D_HIDDEN, num_layers=NUM_LAYERS, modes=MODES, grid_size=G, max_order=max_order, top_j=G, kernel_kind=kind, beta=BETA, sigma_init=sigma, learnable_kernel_bandwidth=False, adaptive_order=False, domain_min=DOMAIN_2D[0], domain_max=DOMAIN_2D[1], fractional_hilbert=fractional_hilbert).to(device())
    opt = _optimizer(model)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    result = TrainResult(model=model)
    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(x1, x2)
        mse = torch.mean((pred - y_train) ** 2)
        loss = mse + LAMBDA_REG * model.regularization_loss(LAMBDA_ORDER, LAMBDA_SMOOTH)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        if all((p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())):
            opt.step()
        sched.step()
        result.history_loss.append(float(loss.item()))
    model.eval()
    with torch.no_grad():
        y_hat = model(x1, x2)
        lo, hi = DOMAIN_2D
        axis_p = np.linspace(lo, hi, N_PLOT_2D)
        x1p, x2p = np.meshgrid(axis_p, axis_p, indexing='xy')
        x1p_t = torch.tensor(x1p, dtype=torch.float32, device=x1.device)
        x2p_t = torch.tensor(x2p, dtype=torch.float32, device=x1.device)
        y_plot = model(x1p_t, x2p_t).detach().cpu().numpy()
    y_np = y_hat.detach().cpu().numpy()
    y_true_np = y_true.detach().cpu().numpy()
    result.y_plot = y_plot
    result.y_test = y_np
    result.test_metrics = metrics(y_np, y_true_np)
    return result

def _dual_adam(model: nn.Module) -> torch.optim.Optimizer:
    named = list(model.named_parameters())
    poly = [p for n, p in named if 'output_weight' not in n]
    output = [p for n, p in named if 'output_weight' in n]
    groups = []
    if poly:
        groups.append({'params': poly, 'lr': LR_POLY})
    if output:
        groups.append({'params': output, 'lr': LR_OUTPUT})
    if not groups:
        groups = [{'params': list(model.parameters()), 'lr': LR_POLY}]
    return torch.optim.Adam(groups, betas=ADAM_BETAS, eps=ADAM_EPS)

def train_regressor(model: nn.Module, fn: Callable[[np.ndarray], np.ndarray], seed: int, epochs: int=EPOCHS) -> TrainResult:
    set_seed(seed)
    data = make_data(fn, seed)
    model = model.to(device())
    opt = _dual_adam(model)
    result = TrainResult(model=model)
    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(data.x_train)
        loss = torch.mean((pred - data.y_train) ** 2)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        result.history_loss.append(float(loss.item()))
    model.eval()
    with torch.no_grad():
        y_test = model(data.x_test).cpu().numpy()
        y_plot = model(data.x_plot).cpu().numpy()
    result.y_test = y_test
    result.y_plot = y_plot
    result.test_metrics = metrics(y_test, data.y_test.cpu().numpy())
    return result

def train_sota_paper(model: nn.Module, fn: Callable[[np.ndarray], np.ndarray], seed: int, epochs: int=60, eps: float=FD_EPS, momentum: float=FD_MOMENTUM, coord_batch: int=FD_COORD_BATCH) -> TrainResult:
    set_seed(seed)
    data = make_data(fn, seed)
    model = model.to(device())
    result = TrainResult(model=model)
    named = list(model.named_parameters())
    flats: List[torch.Tensor] = []
    vflats: List[torch.Tensor] = []
    lrs: List[float] = []
    for n, p in named:
        flats.append(p.view(-1))
        vflats.append(torch.zeros_like(p.view(-1)))
        lrs.append(LR_OUTPUT if 'output_weight' in n else LR_POLY)
    n_tot = int(sum((f.numel() for f in flats)))
    generator = torch.Generator()
    generator.manual_seed(int(seed))

    def mse_value() -> torch.Tensor:
        return torch.mean((model(data.x_train) - data.y_train) ** 2)
    model.train()
    k = max(1, min(int(coord_batch), n_tot))
    for epoch in range(epochs):
        with torch.no_grad():
            generator.manual_seed(int(seed) * 1000 + epoch)
            idx = torch.randint(0, n_tot, (k,), generator=generator)
            for gi in idx.tolist():
                t = int(gi)
                ti = 0
                while t >= flats[ti].numel():
                    t -= flats[ti].numel()
                    ti += 1
                old = flats[ti][t].item()
                flats[ti][t] = old + eps
                loss_plus = mse_value()
                flats[ti][t] = old - eps
                loss_minus = mse_value()
                flats[ti][t] = old
                grad = ((loss_plus - loss_minus) / (2.0 * eps)).item()
                if not math.isfinite(grad):
                    continue
                vflats[ti][t] = momentum * vflats[ti][t] + grad
                flats[ti][t] = old - lrs[ti] * vflats[ti][t]
            result.history_loss.append(float(mse_value().item()))
    model.eval()
    with torch.no_grad():
        y_test = model(data.x_test).cpu().numpy()
        y_plot = model(data.x_plot).cpu().numpy()
    result.y_test = y_test
    result.y_plot = y_plot
    result.test_metrics = metrics(y_test, data.y_test.cpu().numpy())
    return result

def evaluate_plot(model: nn.Module, x_plot: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(x_plot).detach().cpu().numpy()

def has_ahkan(model: nn.Module) -> bool:
    return any((isinstance(m, AdaptiveKANActivation) for m in model.modules()))
