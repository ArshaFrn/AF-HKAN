from typing import Optional
import torch
import torch.nn as nn
from .ahkan_net import AHKAN, AHKAN2D
__all__ = ['AHKANRegressor', 'AHKAN2DRegressor']

class AHKANRegressor(nn.Module):

    def __init__(self, hidden_channels: int=8, num_layers: int=2, modes: int=8, grid_size: int=30, max_order: int=3, top_j: Optional[int]=None, kernel_kind: str='gaussian', beta: float=6.0, sigma_init: float=0.1, learnable_kernel_bandwidth: bool=False, adaptive_order: bool=True, learnable_coefficients: bool=True, use_pou_normalization: bool=True, activation: str='ahkan', residual: bool=True, domain_min: float=0.0, domain_max: float=6.283185307179586, fractional_hilbert: bool=False, spectral_kernel: str='free', clamp_full_window: bool=True, gamma_mode: str='free', spectral_transform: Optional[str]=None, mean_mode: str='default') -> None:
        super().__init__()
        self.domain_min = float(domain_min)
        self.domain_max = float(domain_max)
        if top_j is None:
            top_j = grid_size
        self.net = AHKAN(in_channels=1, out_channels=1, hidden_channels=hidden_channels, num_layers=num_layers, modes=modes, grid_size=grid_size, max_order=max_order, top_j=top_j, kernel_kind=kernel_kind, beta=beta, sigma_init=sigma_init, learnable_kernel_bandwidth=learnable_kernel_bandwidth, activation=activation, adaptive_order=adaptive_order, learnable_coefficients=learnable_coefficients, use_pou_normalization=use_pou_normalization, residual=residual, append_grid=True, fractional_hilbert=fractional_hilbert, spectral_kernel=spectral_kernel, clamp_full_window=clamp_full_window, gamma_mode=gamma_mode, spectral_transform=spectral_transform, mean_mode=mean_mode)

    def _pack(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        span = self.domain_max - self.domain_min
        xn = (x - self.domain_min) / span
        return xn.unsqueeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeezed = x.dim() == 1
        a = self._pack(x)
        y = self.net(a).squeeze(-1)
        return y.squeeze(0) if squeezed else y

    def regularization_loss(self, lambda_order: float=0.001, lambda_smooth: float=0.0003) -> torch.Tensor:
        return self.net.regularization_loss(lambda_order, lambda_smooth)

    def parameter_groups(self):
        return self.net.parameter_groups()

    def mean_effective_order(self) -> float:
        return self.net.mean_effective_order()

    def order_snapshots(self):
        return self.net.order_snapshots()

    def spatial_effective_order(self) -> Optional[torch.Tensor]:
        return self.net.spatial_effective_order()

    def pou_weighted_theta(self, include_gamma: bool=True) -> Optional[torch.Tensor]:
        return self.net.pou_weighted_theta(include_gamma=include_gamma)

class AHKAN2DRegressor(nn.Module):

    def __init__(self, hidden_channels: int=8, num_layers: int=1, modes: int=8, grid_size: int=30, max_order: int=2, top_j: Optional[int]=None, kernel_kind: str='gaussian', beta: float=6.0, sigma_init: float=0.1, learnable_kernel_bandwidth: bool=False, adaptive_order: bool=False, learnable_coefficients: bool=True, use_pou_normalization: bool=True, activation: str='ahkan', residual: bool=True, domain_min: float=-3.141592653589793, domain_max: float=3.141592653589793, fractional_hilbert: bool=False, spectral_kernel: str='free', clamp_full_window: bool=True, gamma_mode: str='free', spectral_transform: Optional[str]=None, mean_mode: str='default') -> None:
        super().__init__()
        self.domain_min = float(domain_min)
        self.domain_max = float(domain_max)
        if top_j is None:
            top_j = grid_size
        self.net = AHKAN2D(in_channels=2, out_channels=1, hidden_channels=hidden_channels, num_layers=num_layers, modes=modes, grid_size=grid_size, max_order=max_order, top_j=top_j, kernel_kind=kernel_kind, beta=beta, sigma_init=sigma_init, learnable_kernel_bandwidth=learnable_kernel_bandwidth, activation=activation, adaptive_order=adaptive_order, learnable_coefficients=learnable_coefficients, use_pou_normalization=use_pou_normalization, residual=residual, fractional_hilbert=fractional_hilbert, spectral_kernel=spectral_kernel, clamp_full_window=clamp_full_window, gamma_mode=gamma_mode, spectral_transform=spectral_transform, mean_mode=mean_mode)

    def _pack(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        span = self.domain_max - self.domain_min
        u = (x1 - self.domain_min) / span
        v = (x2 - self.domain_min) / span
        return torch.stack([u, v], dim=-1).unsqueeze(0)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        y = self.net(self._pack(x1, x2)).squeeze(-1)
        return y.squeeze(0)

    def regularization_loss(self, lambda_order: float=0.001, lambda_smooth: float=0.0003) -> torch.Tensor:
        return self.net.regularization_loss(lambda_order, lambda_smooth)

    def parameter_groups(self):
        return self.net.parameter_groups()
