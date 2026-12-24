from __future__ import annotations
from typing import Callable, Dict
import numpy as np
ArrayFn = Callable[[np.ndarray], np.ndarray]

def f_smooth(x: np.ndarray) -> np.ndarray:
    return np.sin(2 * x) + 0.5 * np.cos(5 * x)

def f_sharp(x: np.ndarray) -> np.ndarray:
    return np.sin(2 * x) + 1.5 * np.tanh(12.0 * (x - 3.0))

def f_sharp_heaviside(x: np.ndarray) -> np.ndarray:
    return np.sin(2 * x) + 0.5 * (x > 3.0).astype(np.float64)

def f_disc(x: np.ndarray) -> np.ndarray:
    return np.sin(2 * x) + 0.5 * (x > 3.0).astype(np.float64)

def f_high(x: np.ndarray) -> np.ndarray:
    return np.sin(2 * x) + 0.3 * np.sin(15.0 * x)

def f_poly(x: np.ndarray) -> np.ndarray:
    return 0.1 * x ** 3 - 0.5 * x ** 2 + x - 1.0

def f_complex(x: np.ndarray) -> np.ndarray:
    return np.sin(2 * x) + 0.5 * np.cos(5 * x) + 0.2 * x ** 2 + np.tanh(10.0 * (x - 3.0))

def f_hybrid(x: np.ndarray) -> np.ndarray:
    return np.sin(2 * x) + 0.3 * np.cos(5 * x) + 1.2 * np.tanh(15.0 * (x - 3.5)) + 0.8 * np.tanh(20.0 * (x - 5.0))

def f_burst(x: np.ndarray) -> np.ndarray:
    burst = (np.abs(x - 3.5) < 0.5).astype(np.float64) * 2.0 * np.sin(30.0 * (x - 3.5))
    return 0.5 * x + np.sin(x) + burst + np.tanh(12.0 * (x - 5.0))
FUNCTIONS: Dict[str, ArrayFn] = {'smooth': f_smooth, 'sharp': f_sharp, 'sharp_heaviside': f_sharp_heaviside, 'disc': f_disc, 'high': f_high, 'poly': f_poly, 'complex': f_complex, 'hybrid': f_hybrid, 'burst': f_burst}
ORDER_SELECTION = {'Smooth Sinusoidal': f_smooth, 'Sharp Transition': f_sharp_heaviside, 'Discontinuous Step': f_disc, 'High Frequency': f_high, 'Polynomial': f_poly, 'Complex Mixed': f_complex}
KERNEL_COMPARISON = {'Sharp Transition': f_sharp, 'High Frequency': f_high, 'Complex Mixed': f_complex}
SOTA_COMPARISON = {'Complex Mixed': f_complex, 'Sharp-Smooth Hybrid': f_hybrid, 'Localized Burst': f_burst}

def f2d_additive(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return np.sin(x1) + np.cos(x2)

def f2d_sharp_smooth(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return np.tanh(3.0 * x1) + 0.5 * np.sin(x2)

def f2d_poly_sin(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return 0.3 * x1 ** 3 - 0.2 * x2 ** 2 + 0.5 * np.sin(x1)
FUNCTIONS_2D: Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {'Additive': f2d_additive, 'Sharp+Smooth': f2d_sharp_smooth, 'Polynomial+Sin': f2d_poly_sin}
