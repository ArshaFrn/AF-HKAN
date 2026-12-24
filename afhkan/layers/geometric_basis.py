import math
import torch
import torch.nn as nn
import torch.nn.functional as F
__all__ = ['soft_order_gate_weights', 'continuous_effective_order', 'SoftOrderGate', 'KANBasisFunction']

def soft_order_gate_weights(alpha: torch.Tensor, r_max: int, beta: float) -> torch.Tensor:
    degrees = torch.arange(r_max + 1, dtype=alpha.dtype, device=alpha.device)
    z = beta * (F.softplus(alpha).unsqueeze(-1) - degrees)
    return torch.sigmoid(z)

def continuous_effective_order(alpha: torch.Tensor, r_max: int, beta: float) -> torch.Tensor:
    return soft_order_gate_weights(alpha, r_max, beta).sum(dim=-1) - 1.0

class SoftOrderGate(nn.Module):

    def __init__(self, num_channels: int, grid_size: int, r_max: int, beta: float=3.0, adaptive_order: bool=True) -> None:
        super().__init__()
        self.r_max = r_max
        self.beta = beta
        self.adaptive_order = adaptive_order
        init_alpha = math.log(math.expm1(2.0))
        self.alpha = nn.Parameter(torch.full((num_channels, grid_size), float(init_alpha)))

    def gate_weights(self) -> torch.Tensor:
        if not self.adaptive_order:
            shape = (*self.alpha.shape, self.r_max + 1)
            return torch.ones(shape, dtype=self.alpha.dtype, device=self.alpha.device)
        return soft_order_gate_weights(self.alpha, self.r_max, self.beta)

    def effective_order(self) -> torch.Tensor:
        if not self.adaptive_order:
            return torch.full_like(self.alpha, float(self.r_max))
        return continuous_effective_order(self.alpha, self.r_max, self.beta)

    def extra_repr(self) -> str:
        return f'r_max={self.r_max}, beta={self.beta}, adaptive_order={self.adaptive_order}'

def _horner_gather_eval(theta: torch.Tensor, gate: SoftOrderGate, factorial: torch.Tensor, s: torch.Tensor, node_indices: torch.Tensor) -> torch.Tensor:
    B, C, N, J = node_indices.shape
    G = theta.shape[1]
    r_max = theta.shape[-1] - 1
    W_full = gate.gate_weights()

    def gather_degree(table_cg: torch.Tensor) -> torch.Tensor:
        src = table_cg.reshape(1, C, 1, G).expand(B, C, N, G)
        return torch.gather(src, dim=3, index=node_indices)

    def coeff_at(m: int) -> torch.Tensor:
        theta_m = gather_degree(theta[..., m])
        w_m = gather_degree(W_full[..., m])
        return w_m * theta_m / factorial[m]
    acc = coeff_at(r_max)
    for m in range(r_max - 1, -1, -1):
        acc = acc * s + coeff_at(m)
    return acc

class KANBasisFunction(nn.Module):

    def __init__(self, num_channels: int, grid_size: int, max_order: int, beta: float=3.0, adaptive_order: bool=True, learnable_coefficients: bool=True) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.max_order = max_order
        self.gate = SoftOrderGate(num_channels, grid_size, max_order, beta, adaptive_order)
        theta = torch.zeros(num_channels, grid_size, max_order + 1)
        theta[..., 0] = 0.01 * torch.randn(num_channels, grid_size)
        self.theta = nn.Parameter(theta, requires_grad=learnable_coefficients)
        factorial = torch.tensor([math.factorial(m) for m in range(max_order + 1)], dtype=torch.float32)
        self.register_buffer('_factorial', factorial)

    def forward(self, s: torch.Tensor, node_indices: torch.Tensor) -> torch.Tensor:
        return _horner_gather_eval(self.theta, self.gate, self._factorial, s, node_indices)

    def extra_repr(self) -> str:
        return f'grid_size={self.grid_size}, max_order={self.max_order}'
