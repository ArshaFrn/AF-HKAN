from .adaptive_kan import AdaptiveKANActivation, DomainCompression
from .geometric_basis import KANBasisFunction, SoftOrderGate, continuous_effective_order, soft_order_gate_weights
from .hilbert_spectral import HilbertSpectralConv, HilbertSpectralConv2d
from .kernel import KERNEL_KINDS, LocalizationResult, PartitionOfUnityKernel
__all__ = ['AdaptiveKANActivation', 'DomainCompression', 'KANBasisFunction', 'SoftOrderGate', 'continuous_effective_order', 'soft_order_gate_weights', 'HilbertSpectralConv', 'HilbertSpectralConv2d', 'KERNEL_KINDS', 'LocalizationResult', 'PartitionOfUnityKernel']
