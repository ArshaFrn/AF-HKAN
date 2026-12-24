from __future__ import annotations
import math
import torch
import torch.nn as nn
from configs.common import D_HIDDEN, DOMAIN, G, device
from experiments.common.train_utils import set_seed
__all__ = ['SOTA_NAMES', 'build_sota']
SOTA_NAMES = ('Sine-KAN', 'BSpline-KAN', 'Fourier-KAN', 'Wavelet-KAN', 'ReLU-KAN')

class _DomainWrapper(nn.Module):

    def __init__(self, inner: nn.Module, lo: float, hi: float) -> None:
        super().__init__()
        self.inner = inner
        self.lo = float(lo)
        self.hi = float(hi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = ((x.reshape(-1) - self.lo) / (self.hi - self.lo)).unsqueeze(-1)
        return self.inner(xn).reshape(-1)

class BasisKAN(nn.Module):

    def __init__(self, hidden: int, n_basis: int, weight_std: float, out_std: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden, n_basis) * weight_std)
        self.output_weight = nn.Parameter(torch.randn(hidden) * out_std)

    def mix(self, basis: torch.Tensor) -> torch.Tensor:
        hidden = basis.matmul(self.weight.t())
        return hidden.matmul(self.output_weight).unsqueeze(-1)

class SineGaussianKAN(BasisKAN):

    def __init__(self, hidden: int, grid: int, omega: float=10.0, sigma: float=0.1) -> None:
        super().__init__(hidden, grid, weight_std=math.sqrt(2.0 / grid), out_std=math.sqrt(2.0 / hidden))
        self.omega = omega
        self.sigma = sigma
        self.register_buffer('mu', torch.linspace(0.0, 1.0, grid))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = x - self.mu
        basis = torch.sin(self.omega * d) * torch.exp(-0.5 * (d / self.sigma) ** 2)
        return self.mix(basis)

class GaussianRBFKAN(BasisKAN):

    def __init__(self, hidden: int, grid: int, sigma: float=0.15) -> None:
        super().__init__(hidden, grid, weight_std=math.sqrt(2.0 / grid), out_std=math.sqrt(2.0 / hidden))
        self.sigma = sigma
        self.register_buffer('mu', torch.linspace(0.0, 1.0, grid))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = x - self.mu
        basis = torch.exp(-0.5 * (d / self.sigma) ** 2)
        return self.mix(basis)

class GaussianApproxBSplineKAN(BasisKAN):

    def __init__(self, hidden: int, grid: int) -> None:
        super().__init__(hidden, grid, weight_std=math.sqrt(2.0 / grid), out_std=math.sqrt(2.0 / hidden))
        h = 1.0 / max(grid - 1, 1)
        self.sigma = h / math.sqrt(3.0)
        self.register_buffer('mu', torch.linspace(0.0, 1.0, grid))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = x - self.mu
        basis = torch.exp(-0.5 * (d / self.sigma) ** 2)
        return self.mix(basis)

class FourierKAN(BasisKAN):

    def __init__(self, hidden: int, n_freq: int=30) -> None:
        n_basis = 2 * n_freq
        super().__init__(hidden, n_basis, weight_std=math.sqrt(1.0 / n_freq), out_std=math.sqrt(2.0 / hidden))
        self.register_buffer('freq', torch.arange(1, n_freq + 1, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ang = 2.0 * math.pi * x * self.freq
        basis = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)
        return self.mix(basis)

class MorletWaveletKAN(BasisKAN):

    def __init__(self, hidden: int, grid: int, sigma: float=0.15, omega0: float=5.0) -> None:
        super().__init__(hidden, grid, weight_std=math.sqrt(2.0 / grid), out_std=math.sqrt(2.0 / hidden))
        self.sigma = sigma
        self.omega0 = omega0
        self.register_buffer('mu', torch.linspace(0.0, 1.0, grid))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = (x - self.mu) / self.sigma
        basis = torch.cos(self.omega0 * t) * torch.exp(-0.5 * t ** 2)
        return self.mix(basis)

class ReluKAN(BasisKAN):

    def __init__(self, hidden: int, grid: int, width: float=0.15) -> None:
        super().__init__(hidden, grid, weight_std=math.sqrt(2.0 / grid), out_std=math.sqrt(2.0 / hidden))
        self.width = width
        self.register_buffer('mu', torch.linspace(0.0, 1.0, grid))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        basis = torch.relu(1.0 - (x - self.mu).abs() / self.width)
        return self.mix(basis)

def _make_inner(name: str, hidden: int, grid: int, span: float=1.0) -> nn.Module:
    if name == 'KAN':
        return GaussianRBFKAN(hidden, grid, sigma=0.15 / span)
    if name == 'Sine-KAN':
        return SineGaussianKAN(hidden, grid, omega=10.0, sigma=0.1)
    if name == 'BSpline-KAN':
        return GaussianApproxBSplineKAN(hidden, grid)
    if name == 'Fourier-KAN':
        return FourierKAN(hidden, n_freq=grid)
    if name == 'Wavelet-KAN':
        return MorletWaveletKAN(hidden, grid, sigma=0.15, omega0=5.0)
    if name == 'ReLU-KAN':
        return ReluKAN(hidden, grid, width=0.15)
    raise ValueError(f'Unknown SOTA model {name!r}; choose from {SOTA_NAMES}')

def build_sota(name: str, seed: int, hidden: int | None=None, grid: int | None=None, domain: tuple[float, float] | None=None) -> nn.Module:
    if hidden is None:
        hidden = D_HIDDEN
    if grid is None:
        grid = G
    lo, hi = DOMAIN if domain is None else domain
    set_seed(seed)
    inner = _make_inner(name, hidden, grid, span=hi - lo)
    return _DomainWrapper(inner, lo, hi).to(device())
