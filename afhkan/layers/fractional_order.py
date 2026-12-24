from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn
from ..ops.hilbert import hilbert_transform
from .adaptive_kan import AdaptiveKANActivation
__all__ = ['FullFractionalHilbert']

class FullFractionalHilbert(nn.Module):

    def __init__(self, channels: int, grid_size: int=30, max_order: int=3, top_j: Optional[int]=None, kernel_kind: str='gaussian', beta: float=6.0, sigma_init: float=0.1) -> None:
        super().__init__()
        self.channels = channels
        self.order_net = AdaptiveKANActivation(num_channels=channels, grid_size=grid_size, max_order=max_order, top_j=grid_size if top_j is None else top_j, kernel_kind=kernel_kind, beta=beta, sigma_init=sigma_init, learnable_kernel_bandwidth=True, adaptive_order=True, learnable_coefficients=True, use_pou_normalization=True)
        self._nu: Optional[torch.Tensor] = None

    def nu_field(self, n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        t = torch.linspace(0.0, 1.0, n, device=device, dtype=dtype)
        coord = t.view(1, 1, n).expand(1, self.channels, n)
        raw = self.order_net(coord)
        nu = 2.0 * torch.sigmoid(raw)
        self._nu = nu
        return nu

    def mean_order(self) -> Optional[torch.Tensor]:
        if self._nu is None:
            return None
        return self._nu.mean()

    def apply(self, v: torch.Tensor) -> torch.Tensor:
        nu = self.nu_field(v.shape[-1], v.device, v.dtype)
        phi = nu * (torch.pi / 2)
        return torch.cos(phi) * v + torch.sin(phi) * hilbert_transform(v)

    def inverse(self, v: torch.Tensor) -> torch.Tensor:
        if self._nu is not None and self._nu.shape[-1] == v.shape[-1]:
            nu = self._nu
        else:
            nu = self.nu_field(v.shape[-1], v.device, v.dtype)
        phi = nu * (torch.pi / 2)
        return torch.cos(phi) * v - torch.sin(phi) * hilbert_transform(v)
