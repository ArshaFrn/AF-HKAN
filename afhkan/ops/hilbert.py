from functools import lru_cache
import torch
__all__ = ['project_v0', 'hilbert_transform', 'inverse_hilbert_transform', 'fractional_hilbert', 'inverse_fractional_hilbert']

def project_v0(v: torch.Tensor, dim: int=-1) -> torch.Tensor:
    n = v.shape[dim]
    V = torch.fft.rfft(v, n=n, dim=dim).clone()
    axis = dim % v.dim()
    idx_dc = [slice(None)] * v.dim()
    idx_dc[axis] = 0
    V[tuple(idx_dc)] = 0
    if n % 2 == 0:
        idx_nyq = [slice(None)] * v.dim()
        idx_nyq[axis] = -1
        V[tuple(idx_nyq)] = 0
    return torch.fft.irfft(V, n=n, dim=dim)

@lru_cache(maxsize=None)
def _hilbert_multiplier(n: int, device_str: str, dtype_str: str) -> torch.Tensor:
    device = torch.device(device_str)
    dtype = getattr(torch, dtype_str)
    num_bins = n // 2 + 1
    mult = torch.ones(num_bins, dtype=dtype, device=device) * -1j
    mult[0] = 0
    if n % 2 == 0:
        mult[-1] = 0
    return mult

def hilbert_transform(v: torch.Tensor, dim: int=-1) -> torch.Tensor:
    n = v.shape[dim]
    complex_dtype = torch.complex64 if v.dtype == torch.float32 else torch.complex128
    dtype_name = 'complex64' if complex_dtype == torch.complex64 else 'complex128'
    mult = _hilbert_multiplier(n, str(v.device), dtype_name)
    V = torch.fft.rfft(v, n=n, dim=dim)
    axis = dim % v.dim()
    broadcast_shape = [1] * v.dim()
    broadcast_shape[axis] = mult.shape[0]
    mult = mult.reshape(broadcast_shape)
    V = V * mult
    return torch.fft.irfft(V, n=n, dim=dim)

def inverse_hilbert_transform(v: torch.Tensor, dim: int=-1) -> torch.Tensor:
    return -hilbert_transform(v, dim=dim)

def fractional_hilbert(v: torch.Tensor, order: torch.Tensor, dim: int=-1) -> torch.Tensor:
    phi = order * (torch.pi / 2)
    return torch.cos(phi) * v + torch.sin(phi) * hilbert_transform(v, dim=dim)

def inverse_fractional_hilbert(v: torch.Tensor, order: torch.Tensor, dim: int=-1) -> torch.Tensor:
    phi = order * (torch.pi / 2)
    return torch.cos(phi) * v - torch.sin(phi) * hilbert_transform(v, dim=dim)
