from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..layers.adaptive_kan import AdaptiveKANActivation
from ..layers.hilbert_spectral import HilbertSpectralConv, HilbertSpectralConv2d
__all__ = ['AHKANBlock', 'AHKANBlock2d']
_FIXED_ACTIVATIONS = {'gelu': F.gelu, 'relu': F.relu, 'tanh': torch.tanh, 'identity': lambda x: x}

class _FixedActivation(nn.Module):

    def __init__(self, name: str) -> None:
        super().__init__()
        if name not in _FIXED_ACTIVATIONS:
            raise ValueError(f'Unknown fixed activation {name!r}; choose from {list(_FIXED_ACTIVATIONS)}')
        self.name = name

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return _FIXED_ACTIVATIONS[self.name](z)

    def extra_repr(self) -> str:
        return f'name={self.name!r}'

class AHKANBlock(nn.Module):

    def __init__(self, channels: int, modes: int, grid_size: int=16, max_order: int=3, top_j: int=4, kernel_kind: str='gaussian', beta: float=3.0, sigma_init: Optional[float]=None, learnable_kernel_bandwidth: bool=True, activation: str='ahkan', adaptive_order: bool=True, learnable_coefficients: bool=True, use_pou_normalization: bool=True, residual: bool=True, fractional_hilbert: bool=False, spectral_kernel: str='free', clamp_full_window: bool=True, gamma_mode: str='free', spectral_transform: Optional[str]=None, mean_mode: str='default') -> None:
        super().__init__()
        self.residual = residual
        self.local = nn.Conv1d(channels, channels, kernel_size=1)
        self.global_branch = HilbertSpectralConv(channels, channels, modes, fractional_hilbert=fractional_hilbert, spectral_kernel=spectral_kernel, kan_grid_size=grid_size, kan_max_order=max_order, kan_top_j=top_j, kan_kernel_kind=kernel_kind, kan_beta=beta, kan_sigma=0.1 if sigma_init is None else float(sigma_init), spectral_transform=spectral_transform, mean_mode=mean_mode)
        if activation == 'ahkan':
            self.nonlinearity: nn.Module = AdaptiveKANActivation(num_channels=channels, grid_size=grid_size, max_order=max_order, top_j=top_j, kernel_kind=kernel_kind, beta=beta, sigma_init=sigma_init, learnable_kernel_bandwidth=learnable_kernel_bandwidth, adaptive_order=adaptive_order, learnable_coefficients=learnable_coefficients, use_pou_normalization=use_pou_normalization, clamp_full_window=clamp_full_window, gamma_mode=gamma_mode)
        else:
            self.nonlinearity = _FixedActivation(activation)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        z = self.local(v) + self.global_branch(v)
        out = self.nonlinearity(z)
        return v + out if self.residual else out

def _make_ahkan_or_fixed(channels: int, grid_size: int, max_order: int, top_j: int, kernel_kind: str, beta: float, sigma_init: Optional[float], learnable_kernel_bandwidth: bool, activation: str, adaptive_order: bool, learnable_coefficients: bool, use_pou_normalization: bool, clamp_full_window: bool=True, gamma_mode: str='free') -> nn.Module:
    if activation == 'ahkan':
        return AdaptiveKANActivation(num_channels=channels, grid_size=grid_size, max_order=max_order, top_j=top_j, kernel_kind=kernel_kind, beta=beta, sigma_init=sigma_init, learnable_kernel_bandwidth=learnable_kernel_bandwidth, adaptive_order=adaptive_order, learnable_coefficients=learnable_coefficients, use_pou_normalization=use_pou_normalization, clamp_full_window=clamp_full_window, gamma_mode=gamma_mode)
    return _FixedActivation(activation)

class AHKANBlock2d(nn.Module):

    def __init__(self, channels: int, modes: int, grid_size: int=16, max_order: int=3, top_j: int=4, kernel_kind: str='gaussian', beta: float=3.0, sigma_init: Optional[float]=None, learnable_kernel_bandwidth: bool=True, activation: str='ahkan', adaptive_order: bool=True, learnable_coefficients: bool=True, use_pou_normalization: bool=True, residual: bool=True, fractional_hilbert: bool=False, spectral_kernel: str='free', clamp_full_window: bool=True, gamma_mode: str='free', spectral_transform: Optional[str]=None, mean_mode: str='default') -> None:
        super().__init__()
        self.residual = residual
        self.local = nn.Conv2d(channels, channels, kernel_size=1)
        self.global_branch = HilbertSpectralConv2d(channels, modes, fractional_hilbert=fractional_hilbert, spectral_kernel=spectral_kernel, kan_grid_size=grid_size, kan_max_order=max_order, kan_top_j=top_j, kan_kernel_kind=kernel_kind, kan_beta=beta, kan_sigma=0.1 if sigma_init is None else float(sigma_init), spectral_transform=spectral_transform, mean_mode=mean_mode)
        self.nonlinearity = _make_ahkan_or_fixed(channels, grid_size, max_order, top_j, kernel_kind, beta, sigma_init, learnable_kernel_bandwidth, activation, adaptive_order, learnable_coefficients, use_pou_normalization, clamp_full_window=clamp_full_window, gamma_mode=gamma_mode)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        B, C, H, W = v.shape
        z = self.local(v) + self.global_branch(v)
        out = self.nonlinearity(z.reshape(B, C, H * W)).reshape(B, C, H, W)
        return v + out if self.residual else out
