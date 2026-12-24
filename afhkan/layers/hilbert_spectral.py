from typing import Optional
import torch
import torch.nn as nn
from ..ops.hilbert import hilbert_transform, inverse_hilbert_transform, project_v0
from .fractional_order import FullFractionalHilbert
from .spectral_kernel import AdaptiveHermiteSpectralKernel
__all__ = ['HilbertSpectralConv', 'HilbertSpectralConv2d']

class HilbertSpectralConv(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, modes: int, fractional_hilbert: bool=False, spectral_kernel: str='free', spec_grid_size: int=4, spec_max_order: int=2, kan_grid_size: int=30, kan_max_order: int=3, kan_top_j: Optional[int]=None, kan_kernel_kind: str='gaussian', kan_beta: float=6.0, kan_sigma: float=0.1, spectral_transform: Optional[str]=None, mean_mode: str='default') -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        if spectral_transform is None:
            spectral_transform = 'fractional_hilbert' if fractional_hilbert else 'hilbert'
        valid_transforms = ('hilbert', 'fractional_hilbert', 'mod_symmetric', 'mod_post', 'mod_signed')
        if spectral_transform not in valid_transforms:
            raise ValueError(f'spectral_transform must be one of {valid_transforms}, got {spectral_transform!r}')
        if mean_mode not in ('default', 'zero_spectral', 'shared_dc_bypass'):
            raise ValueError(f"mean_mode must be 'default', 'zero_spectral', or 'shared_dc_bypass', got {mean_mode!r}")
        self.spectral_transform = spectral_transform
        self.mean_mode = mean_mode
        self.fractional_hilbert = spectral_transform == 'fractional_hilbert'
        if spectral_kernel not in ('free', 'ahsk'):
            raise ValueError(f"spectral_kernel must be 'free' or 'ahsk', got {spectral_kernel!r}")
        self.spectral_kernel = spectral_kernel
        if spectral_transform in ('fractional_hilbert', 'mod_symmetric', 'mod_post', 'mod_signed'):
            self.fractional = FullFractionalHilbert(in_channels, grid_size=kan_grid_size, max_order=kan_max_order, top_j=kan_top_j, kernel_kind=kan_kernel_kind, beta=kan_beta, sigma_init=kan_sigma)
        if spectral_kernel == 'free':
            scale = 1.0 / (in_channels * out_channels)
            self.weight = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes, 2))
        elif spectral_kernel == 'ahsk':
            self.ahsk = AdaptiveHermiteSpectralKernel(in_channels, out_channels, grid_size=spec_grid_size, max_order=spec_max_order)

    def hilbert_order(self) -> Optional[torch.Tensor]:
        if not self.fractional_hilbert:
            return None
        return self.fractional.mean_order()

    def _complex_weight(self, n_modes: int) -> torch.Tensor:
        if self.spectral_kernel == 'free':
            weight = torch.view_as_complex(self.weight.contiguous())
            return weight[:, :, :n_modes]
        return self.ahsk.symbol(n_modes, self.modes)

    def _modulation_field(self, n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        t = torch.linspace(0.0, 1.0, n, device=device, dtype=dtype)
        coord = t.view(1, 1, n).expand(1, self.in_channels, n)
        raw = self.fractional.order_net(coord)
        if self.spectral_transform == 'mod_signed':
            return 1.0 + 2.0 * torch.tanh(raw)
        return 2.0 * torch.sigmoid(raw)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        B, _, N = v.shape
        dc_term = None
        if self.mean_mode in ('zero_spectral', 'shared_dc_bypass'):
            if self.mean_mode == 'shared_dc_bypass':
                v_mean = v.mean(dim=-1)
                w0_real = self._complex_weight(1)[..., 0].real
                dc_term = torch.einsum('bi,io->bo', v_mean, w0_real).unsqueeze(-1)
            v_in = project_v0(v)
        else:
            v_in = v
        if self.spectral_transform == 'fractional_hilbert':
            v_hat = self.fractional.apply(v_in)
        elif self.spectral_transform == 'hilbert':
            v_hat = hilbert_transform(v_in)
        elif self.spectral_transform == 'mod_post':
            v_hat = hilbert_transform(v_in)
        else:
            m = self._modulation_field(N, v.device, v.dtype)
            v_hat = hilbert_transform(m * v_in)
        V = torch.fft.rfft(v_hat, n=N, dim=-1)
        num_bins = V.shape[-1]
        K = min(self.modes, num_bins)
        weight = self._complex_weight(K)
        out_ft = torch.zeros(B, self.out_channels, num_bins, dtype=V.dtype, device=V.device)
        out_ft[..., :K] = torch.einsum('bik,iok->bok', V[..., :K], weight)
        g_hat = torch.fft.irfft(out_ft, n=N, dim=-1)
        if self.spectral_transform == 'fractional_hilbert':
            g = self.fractional.inverse(g_hat)
        elif self.spectral_transform == 'hilbert':
            g = inverse_hilbert_transform(g_hat)
        else:
            m = self._modulation_field(N, v.device, v.dtype)
            g = m * inverse_hilbert_transform(g_hat)
        if self.mean_mode in ('zero_spectral', 'shared_dc_bypass'):
            g = project_v0(g)
            if dc_term is not None:
                g = g + dc_term
        return g

    def extra_repr(self) -> str:
        return f'in_channels={self.in_channels}, out_channels={self.out_channels}, modes={self.modes}, fractional_hilbert={self.fractional_hilbert}, spectral_kernel={self.spectral_kernel!r}'

class HilbertSpectralConv2d(nn.Module):

    def __init__(self, channels: int, modes: int, fractional_hilbert: bool=False, spectral_kernel: str='free', spec_grid_size: int=4, spec_max_order: int=2, kan_grid_size: int=30, kan_max_order: int=3, kan_top_j: Optional[int]=None, kan_kernel_kind: str='gaussian', kan_beta: float=6.0, kan_sigma: float=0.1, spectral_transform: Optional[str]=None, mean_mode: str='default') -> None:
        super().__init__()
        kwargs = dict(fractional_hilbert=fractional_hilbert, spectral_kernel=spectral_kernel, spec_grid_size=spec_grid_size, spec_max_order=spec_max_order, kan_grid_size=kan_grid_size, kan_max_order=kan_max_order, kan_top_j=kan_top_j, kan_kernel_kind=kan_kernel_kind, kan_beta=kan_beta, kan_sigma=kan_sigma, spectral_transform=spectral_transform, mean_mode=mean_mode)
        self.conv_x = HilbertSpectralConv(channels, channels, modes, **kwargs)
        self.conv_y = HilbertSpectralConv(channels, channels, modes, **kwargs)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        B, C, H, W = v.shape
        gx = self.conv_x(v.permute(0, 2, 1, 3).reshape(B * H, C, W))
        gx = gx.reshape(B, H, C, W).permute(0, 2, 1, 3)
        gy = self.conv_y(v.permute(0, 3, 1, 2).reshape(B * W, C, H))
        gy = gy.reshape(B, W, C, H).permute(0, 2, 3, 1)
        return gx + gy
