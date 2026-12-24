from __future__ import annotations
import math
import torch
import torch.nn as nn
from .geometric_basis import soft_order_gate_weights
__all__ = ['AdaptiveHermiteSpectralKernel']

class AdaptiveHermiteSpectralKernel(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, grid_size: int=4, max_order: int=2, sigma: float=0.35, beta: float=6.0) -> None:
        super().__init__()
        if grid_size < 2:
            raise ValueError('AHSK frequency grid needs at least 2 nodes')
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.grid_size = grid_size
        self.max_order = max_order
        self.sigma = float(sigma)
        self.beta = float(beta)
        init_gate = math.log(math.expm1(2.0))
        self.freq_gate = nn.Parameter(torch.full((in_channels, out_channels, grid_size), float(init_gate)))
        scale = 1.0 / (in_channels * out_channels)
        coeff = torch.zeros(2, in_channels, out_channels, grid_size, max_order + 1)
        coeff[..., 0] = scale * torch.randn(2, in_channels, out_channels, grid_size)
        self.freq_coeff = nn.Parameter(coeff)
        self.register_buffer('mu', torch.linspace(0.0, 1.0, grid_size))

    def symbol(self, n_modes: int, n_ref: int) -> torch.Tensor:
        if n_modes <= 0:
            raise ValueError('n_modes must be positive')
        denom = max(int(n_ref) - 1, 1)
        t = torch.arange(n_modes, device=self.mu.device, dtype=self.freq_coeff.dtype) / denom
        dist = t.unsqueeze(1) - self.mu.unsqueeze(0)
        weights = torch.exp(-0.5 * (dist / self.sigma) ** 2)
        denom_w = weights.sum(dim=-1, keepdim=True).clamp_min(1e-06)
        pou = weights / denom_w
        acc = torch.zeros(2, self.in_channels, self.out_channels, n_modes, self.grid_size, dtype=self.freq_coeff.dtype, device=self.freq_coeff.device)
        gate = soft_order_gate_weights(self.freq_gate, self.max_order, self.beta)
        gated = self.freq_coeff * gate.unsqueeze(0)
        power = torch.ones_like(dist)
        for m in range(self.max_order + 1):
            basis = power / math.factorial(m)
            acc = acc + gated[..., m].unsqueeze(3) * basis.view(1, 1, 1, n_modes, self.grid_size)
            power = power * dist
        phi = (acc * pou.view(1, 1, 1, n_modes, self.grid_size)).sum(dim=-1)
        return torch.complex(phi[0], phi[1])
