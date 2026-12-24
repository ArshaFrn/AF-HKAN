import math
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from .geometric_basis import KANBasisFunction
from .kernel import PartitionOfUnityKernel
__all__ = ['DomainCompression', 'AdaptiveKANActivation']

class DomainCompression(nn.Module):

    def __init__(self, num_channels: int, momentum: float=0.1, eps: float=1e-05) -> None:
        super().__init__()
        self.momentum = momentum
        self.eps = eps
        self.register_buffer('running_mean', torch.zeros(num_channels))
        self.register_buffer('running_scale', torch.ones(num_channels))
        self.register_buffer('_initialized', torch.tensor(False))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.training:
            with torch.no_grad():
                batch_mean = z.mean(dim=(0, 2))
                batch_scale = z.std(dim=(0, 2)) + self.eps
                if not bool(self._initialized):
                    self.running_mean.copy_(batch_mean)
                    self.running_scale.copy_(batch_scale)
                    self._initialized.fill_(True)
                else:
                    self.running_mean.mul_(1 - self.momentum).add_(self.momentum * batch_mean)
                    self.running_scale.mul_(1 - self.momentum).add_(self.momentum * batch_scale)
        mean = self.running_mean.view(1, -1, 1)
        scale = self.running_scale.view(1, -1, 1).clamp_min(self.eps)
        return torch.sigmoid((z - mean) / scale)

class AdaptiveKANActivation(nn.Module):

    def __init__(self, num_channels: int, grid_size: int=16, max_order: int=3, top_j: int=4, kernel_kind: str='gaussian', beta: float=3.0, sigma_init: Optional[float]=None, adaptive_order: bool=True, learnable_coefficients: bool=True, learnable_kernel_bandwidth: bool=True, use_pou_normalization: bool=True, clamp_full_window: bool=True, gamma_mode: str='free') -> None:
        super().__init__()
        if gamma_mode not in ('free', 'positive', 'fixed_one'):
            raise ValueError(f"Unknown gamma_mode {gamma_mode!r}; expected 'free', 'positive', or 'fixed_one'")
        self.use_pou_normalization = use_pou_normalization
        self.gamma_mode = gamma_mode
        self.compress = DomainCompression(num_channels)
        self.kernel = PartitionOfUnityKernel(grid_size=grid_size, top_j=top_j, kernel_kind=kernel_kind, sigma_init=sigma_init, learnable_bandwidth=learnable_kernel_bandwidth, clamp_full_window=clamp_full_window)
        self.basis = KANBasisFunction(num_channels=num_channels, grid_size=grid_size, max_order=max_order, beta=beta, adaptive_order=adaptive_order, learnable_coefficients=learnable_coefficients)
        if gamma_mode == 'free':
            self.gamma = nn.Parameter(torch.ones(num_channels))
        elif gamma_mode == 'positive':
            init_raw = math.log(math.expm1(1.0))
            self.gamma_raw = nn.Parameter(torch.full((num_channels,), float(init_raw)))
        else:
            self.register_buffer('gamma', torch.ones(num_channels))
        self.beta_out = nn.Parameter(torch.zeros(num_channels))

    def effective_gamma(self) -> torch.Tensor:
        if self.gamma_mode == 'positive':
            return F.softplus(self.gamma_raw) + 1e-06
        return self.gamma

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zeta = self.compress(z)
        loc = self.kernel(zeta)
        s = zeta.unsqueeze(-1) - loc.mu_selected
        numerator = self.basis(s, loc.node_indices)
        weighted = (numerator * loc.weights).sum(dim=-1)
        phi = weighted / loc.denominator if self.use_pou_normalization else weighted
        gamma_eff = self.effective_gamma()
        with torch.no_grad():
            r_bar = self.basis.gate.effective_order()
            B, C, N, J = loc.node_indices.shape
            G = r_bar.shape[-1]
            r_src = r_bar.view(1, C, 1, G).expand(B, C, N, G)
            r_sel = torch.gather(r_src, dim=3, index=loc.node_indices)
            pou_w = loc.weights / loc.denominator.unsqueeze(-1)
            self._last_spatial_rbar = (r_sel * pou_w).sum(dim=-1)
            n_deg = self.basis.theta.shape[-1]
            W_full = self.basis.gate.gate_weights()
            thetas_raw = []
            thetas_eff = []
            g_bc = gamma_eff.view(1, C, 1)
            for m in range(n_deg):
                src = self.basis.theta[..., m].reshape(1, C, 1, G).expand(B, C, N, G)
                sel = torch.gather(src, dim=3, index=loc.node_indices)
                raw_m = (sel * pou_w).sum(dim=-1)
                thetas_raw.append(raw_m)
                w_src = W_full[..., m].reshape(1, C, 1, G).expand(B, C, N, G)
                w_sel = torch.gather(w_src, dim=3, index=loc.node_indices)
                eff_m = g_bc * (sel * w_sel * pou_w).sum(dim=-1)
                thetas_eff.append(eff_m)
            self._last_theta = torch.stack(thetas_raw, dim=-1)
            self._last_theta_effective = torch.stack(thetas_eff, dim=-1)
        return gamma_eff.view(1, -1, 1) * phi + self.beta_out.view(1, -1, 1)

    @torch.no_grad()
    def order_snapshot(self) -> Dict[str, torch.Tensor]:
        r_bar = self.basis.gate.effective_order()
        return {'alpha': self.basis.gate.alpha.detach().cpu(), 'r_bar': r_bar.detach().cpu(), 'mu': self.kernel.mu.detach().cpu()}

    @torch.no_grad()
    def diagnostics(self) -> Dict[str, float]:
        r_bar = self.basis.gate.effective_order()
        return {'effective_order_mean': r_bar.mean().item(), 'effective_order_std': r_bar.std().item(), 'theta_abs_max': self.basis.theta.detach().abs().max().item(), 'kernel_sigma': float(self.kernel.sigma.detach())}
