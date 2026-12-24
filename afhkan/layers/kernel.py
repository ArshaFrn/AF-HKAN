import math
from typing import NamedTuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
__all__ = ['KERNEL_KINDS', 'KERNEL_DEFAULT_SIGMA', 'LocalizationResult', 'PartitionOfUnityKernel', 'evaluate_kernel']
KERNEL_KINDS = ('gaussian', 'laplacian', 'sigmoid', 'cauchy')
KERNEL_DEFAULT_SIGMA = {'gaussian': 0.1, 'laplacian': 0.15, 'cauchy': 0.12, 'sigmoid': 0.1}
SIGMOID_STEEPNESS = 5.0

class LocalizationResult(NamedTuple):
    node_indices: torch.Tensor
    weights: torch.Tensor
    denominator: torch.Tensor
    mu_selected: torch.Tensor

def evaluate_kernel(kind: str, dist: torch.Tensor, sigma: torch.Tensor, grid_size: int, sigmoid_steepness: float=SIGMOID_STEEPNESS) -> torch.Tensor:
    if kind == 'gaussian':
        return torch.exp(-0.5 * (dist / sigma) ** 2)
    if kind == 'laplacian':
        return torch.exp(-dist.abs() / sigma)
    if kind == 'cauchy':
        return 1.0 / (1.0 + (dist / sigma) ** 2)
    if kind == 'sigmoid':
        t = float(grid_size) * dist
        s = torch.sigmoid(sigmoid_steepness * (t + 1.0)) - torch.sigmoid(sigmoid_steepness * (t - 1.0))
        return 0.5 * s.clamp_min(0.0)
    raise ValueError(f'Unknown kernel_kind: {kind!r} (expected one of {KERNEL_KINDS})')

class PartitionOfUnityKernel(nn.Module):

    def __init__(self, grid_size: int, top_j: int=4, kernel_kind: str='gaussian', sigma_init: Optional[float]=None, learnable_bandwidth: bool=True, eps: float=1e-06, clamp_full_window: bool=True) -> None:
        super().__init__()
        if kernel_kind not in KERNEL_KINDS:
            raise ValueError(f'Unknown kernel_kind: {kernel_kind!r} (expected one of {KERNEL_KINDS})')
        if grid_size < 1:
            raise ValueError('grid_size must be >= 1')
        self.grid_size = grid_size
        self.top_j = max(1, min(top_j, grid_size))
        self.kernel_kind = kernel_kind
        self.eps = eps
        self.clamp_full_window = clamp_full_window
        mu = torch.linspace(0.0, 1.0, grid_size)
        self.register_buffer('mu', mu)
        offsets = torch.arange(self.top_j) - (self.top_j - 1) // 2
        self.register_buffer('_offsets', offsets)
        self.register_buffer('_all_nodes', torch.arange(grid_size, dtype=torch.long))
        if sigma_init is None:
            sigma_init = KERNEL_DEFAULT_SIGMA[kernel_kind]
            if kernel_kind == 'gaussian' and grid_size != 30:
                spacing = 1.0 / max(grid_size - 1, 1)
                sigma_init = 1.5 * spacing
        sigma_raw0 = math.log(math.expm1(max(float(sigma_init), 0.0001)))
        if learnable_bandwidth:
            self.sigma_raw = nn.Parameter(torch.tensor(sigma_raw0))
        else:
            self.register_buffer('sigma_raw', torch.tensor(sigma_raw0))

    @property
    def sigma(self) -> torch.Tensor:
        return F.softplus(self.sigma_raw) + 0.0001

    def forward(self, zeta: torch.Tensor) -> LocalizationResult:
        G = self.grid_size
        if not self.clamp_full_window and self.top_j == G:
            node_indices = self._all_nodes.view(1, 1, 1, G).expand(*zeta.shape, G)
        else:
            pos = zeta * (G - 1)
            base = torch.floor(pos).long()
            node_indices = (base.unsqueeze(-1) + self._offsets).clamp(0, G - 1)
        mu_selected = self.mu[node_indices]
        dist = zeta.unsqueeze(-1) - mu_selected
        weights = evaluate_kernel(self.kernel_kind, dist, self.sigma, G)
        denominator = weights.sum(dim=-1).clamp_min(self.eps)
        return LocalizationResult(node_indices, weights, denominator, mu_selected)

    def extra_repr(self) -> str:
        return f'grid_size={self.grid_size}, top_j={self.top_j}, kernel_kind={self.kernel_kind!r}'
