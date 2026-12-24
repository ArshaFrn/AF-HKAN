from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from ..layers.adaptive_kan import AdaptiveKANActivation
from ..losses.regularization import ahkan_regularization
from .ahkan_block import AHKANBlock, AHKANBlock2d
__all__ = ['AHKAN', 'AHKAN2D']

class AHKAN(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int=64, num_layers: int=4, modes: int=16, grid_size: int=16, max_order: int=3, top_j: int=4, kernel_kind: str='gaussian', beta: float=3.0, sigma_init: Optional[float]=None, learnable_kernel_bandwidth: bool=True, activation: str='ahkan', adaptive_order: bool=True, learnable_coefficients: bool=True, use_pou_normalization: bool=True, residual: bool=True, projection_hidden: Optional[int]=None, append_grid: bool=True, fractional_hilbert: bool=False, spectral_kernel: str='free', clamp_full_window: bool=True, gamma_mode: str='free', spectral_transform: Optional[str]=None, mean_mode: str='default') -> None:
        super().__init__()
        self.append_grid = append_grid
        lift_in_channels = in_channels + (1 if append_grid else 0)
        self.lift = nn.Linear(lift_in_channels, hidden_channels)
        self.blocks = nn.ModuleList([AHKANBlock(channels=hidden_channels, modes=modes, grid_size=grid_size, max_order=max_order, top_j=top_j, kernel_kind=kernel_kind, beta=beta, sigma_init=sigma_init, learnable_kernel_bandwidth=learnable_kernel_bandwidth, activation=activation, adaptive_order=adaptive_order, learnable_coefficients=learnable_coefficients, use_pou_normalization=use_pou_normalization, residual=residual, fractional_hilbert=fractional_hilbert, spectral_kernel=spectral_kernel, clamp_full_window=clamp_full_window, gamma_mode=gamma_mode, spectral_transform=spectral_transform, mean_mode=mean_mode) for _ in range(num_layers)])
        proj_hidden = projection_hidden or 2 * hidden_channels
        self.project = nn.Sequential(nn.Linear(hidden_channels, proj_hidden), nn.GELU(), nn.Linear(proj_hidden, out_channels))

    def _with_grid(self, a: torch.Tensor) -> torch.Tensor:
        if not self.append_grid:
            return a
        B, N, _ = a.shape
        grid = torch.linspace(0.0, 1.0, N, device=a.device, dtype=a.dtype)
        grid = grid.view(1, N, 1).expand(B, N, 1)
        return torch.cat([a, grid], dim=-1)

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        a = self._with_grid(a)
        v = self.lift(a)
        v = v.permute(0, 2, 1)
        for block in self.blocks:
            v = block(v)
        v = v.permute(0, 2, 1)
        return self.project(v)

    def regularization_loss(self, lambda_order: float=0.001, lambda_smooth: float=0.0001) -> torch.Tensor:
        return ahkan_regularization(self, lambda_order, lambda_smooth)

    def parameter_groups(self) -> Tuple[List[nn.Parameter], List[nn.Parameter], List[nn.Parameter]]:
        poly: List[nn.Parameter] = []
        output: List[nn.Parameter] = []
        rest: List[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if any((key in name for key in ('theta', 'alpha', 'sigma_raw'))):
                poly.append(param)
            elif any((key in name for key in ('lift', 'project', 'gamma', 'beta_out'))):
                output.append(param)
            else:
                rest.append(param)
        return (poly, output, rest)

    def _activation_charts(self) -> List[AdaptiveKANActivation]:
        return [block.nonlinearity for block in self.blocks if isinstance(block.nonlinearity, AdaptiveKANActivation)]

    @torch.no_grad()
    def mean_effective_order(self) -> float:
        vals = [module.basis.gate.effective_order().mean() for module in self._activation_charts()]
        if not vals:
            return 0.0
        return float(torch.stack(vals).mean().item())

    @torch.no_grad()
    def order_snapshots(self) -> List[Dict[str, torch.Tensor]]:
        return [module.order_snapshot() for module in self._activation_charts()]

    @torch.no_grad()
    def spatial_effective_order(self) -> Optional[torch.Tensor]:
        maps = [module._last_spatial_rbar.mean(dim=1) for module in self._activation_charts() if getattr(module, '_last_spatial_rbar', None) is not None]
        if not maps:
            return None
        return torch.stack(maps, dim=0).mean(dim=0)

    @torch.no_grad()
    def pou_weighted_theta(self, include_gamma: bool=True) -> Optional[torch.Tensor]:
        attr = '_last_theta_effective' if include_gamma else '_last_theta'
        maps = [getattr(module, attr).mean(dim=1) for module in self._activation_charts() if getattr(module, attr, None) is not None]
        if not maps:
            return None
        return torch.stack(maps, dim=0).mean(dim=0)

class AHKAN2D(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int=64, num_layers: int=4, modes: int=16, grid_size: int=16, max_order: int=3, top_j: int=4, kernel_kind: str='gaussian', beta: float=3.0, sigma_init: Optional[float]=None, learnable_kernel_bandwidth: bool=True, activation: str='ahkan', adaptive_order: bool=True, learnable_coefficients: bool=True, use_pou_normalization: bool=True, residual: bool=True, projection_hidden: Optional[int]=None, fractional_hilbert: bool=False, spectral_kernel: str='free', clamp_full_window: bool=True, gamma_mode: str='free', spectral_transform: Optional[str]=None, mean_mode: str='default') -> None:
        super().__init__()
        self.lift = nn.Linear(in_channels, hidden_channels)
        self.blocks = nn.ModuleList([AHKANBlock2d(channels=hidden_channels, modes=modes, grid_size=grid_size, max_order=max_order, top_j=top_j, kernel_kind=kernel_kind, beta=beta, sigma_init=sigma_init, learnable_kernel_bandwidth=learnable_kernel_bandwidth, activation=activation, adaptive_order=adaptive_order, learnable_coefficients=learnable_coefficients, use_pou_normalization=use_pou_normalization, residual=residual, fractional_hilbert=fractional_hilbert, spectral_kernel=spectral_kernel, clamp_full_window=clamp_full_window, gamma_mode=gamma_mode, spectral_transform=spectral_transform, mean_mode=mean_mode) for _ in range(num_layers)])
        proj_hidden = projection_hidden or 2 * hidden_channels
        self.project = nn.Sequential(nn.Linear(hidden_channels, proj_hidden), nn.GELU(), nn.Linear(proj_hidden, out_channels))

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        v = self.lift(a).permute(0, 3, 1, 2)
        for block in self.blocks:
            v = block(v)
        v = v.permute(0, 2, 3, 1)
        return self.project(v)

    def regularization_loss(self, lambda_order: float=0.001, lambda_smooth: float=0.0001) -> torch.Tensor:
        return ahkan_regularization(self, lambda_order, lambda_smooth)

    def parameter_groups(self) -> Tuple[List[nn.Parameter], List[nn.Parameter], List[nn.Parameter]]:
        poly: List[nn.Parameter] = []
        output: List[nn.Parameter] = []
        rest: List[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if any((key in name for key in ('theta', 'alpha', 'sigma_raw'))):
                poly.append(param)
            elif any((key in name for key in ('lift', 'project', 'gamma', 'beta_out'))):
                output.append(param)
            else:
                rest.append(param)
        return (poly, output, rest)
