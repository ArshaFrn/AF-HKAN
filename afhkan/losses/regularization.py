import torch
import torch.nn as nn
from ..layers.adaptive_kan import AdaptiveKANActivation
from ..layers.geometric_basis import continuous_effective_order
__all__ = ['order_penalty', 'smoothness_penalty', 'ahkan_regularization']

def order_penalty(alpha: torch.Tensor, r_max: int, beta: float) -> torch.Tensor:
    return continuous_effective_order(alpha, r_max, beta).sum()

def smoothness_penalty(theta: torch.Tensor) -> torch.Tensor:
    r = theta.shape[-1]
    m = torch.arange(r, dtype=theta.dtype, device=theta.device)
    return (m.pow(2) * theta.pow(2)).sum()

def ahkan_regularization(model: nn.Module, lambda_order: float=0.001, lambda_smooth: float=0.0001) -> torch.Tensor:
    device = next(model.parameters()).device
    total = torch.zeros((), device=device)
    for module in model.modules():
        if isinstance(module, AdaptiveKANActivation):
            gate = module.basis.gate
            if gate.adaptive_order:
                total = total + lambda_order * order_penalty(gate.alpha, gate.r_max, gate.beta)
            total = total + lambda_smooth * smoothness_penalty(module.basis.theta)
    return total
