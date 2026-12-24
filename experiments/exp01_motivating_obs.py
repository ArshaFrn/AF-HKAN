from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
from configs.common import DOMAIN, OUTPUT_FIG, SEEDS, device
from data.synthetic_functions import f_sharp
from experiments.common.kan_baseline import train_kan
from experiments.common.train_utils import train_ahkan
from experiments.common.plotting_style import apply_style, savefig

def _basis_panel(ax, sigma: float, title: str, color: str) -> None:
    lo, hi = DOMAIN
    x = np.linspace(lo, hi, 400)
    centers = np.linspace(lo, hi, 8)
    for mu in centers:
        y = np.exp(-0.5 * ((x - mu) / sigma) ** 2)
        ax.plot(x, y, color=color, lw=1.6, alpha=0.9)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel('$x$')
    ax.set_ylabel('basis')
    ax.set_title(title)
    ax.set_yticks([0, 0.5, 1])

def run() -> Path:
    apply_style()
    print(f'[fig1] device={device()}  seeds={SEEDS}')
    kan, ah, af = ([], [], [])
    for seed in SEEDS:
        print(f'[fig1] seed={seed}')
        kan.append(train_kan(f_sharp, seed).test_metrics['mse'])
        ah.append(train_ahkan(f_sharp, seed, max_order=2, adaptive_order=False).test_metrics['mse'])
        af.append(train_ahkan(f_sharp, seed, max_order=2, adaptive_order=False, fractional_hilbert=True).test_metrics['mse'])
    kan_m = float(np.mean(kan))
    ah_m = float(np.mean(ah))
    af_m = float(np.mean(af))
    reduction = 100.0 * (kan_m - ah_m) / kan_m
    reduction_af = 100.0 * (kan_m - af_m) / kan_m
    print(f'[fig1] KAN {kan_m:.4f}  A-HKAN-r2 {ah_m:.4f} ({reduction:.1f}%)  AF-HKAN-r2 {af_m:.4f} ({reduction_af:.1f}%)')
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 6.4))
    fig.subplots_adjust(hspace=0.38, top=0.88, bottom=0.12)
    _basis_panel(axes[0], sigma=0.85, title='Classical KAN — wide overlapping bases', color='#d62728')
    _basis_panel(axes[1], sigma=0.28, title='A-HKAN — localized expansion along x', color='#1f77b4')
    fig.suptitle(f'A-HKAN-r2 is {reduction:.1f}% lower and AF-HKAN-r2 is {reduction_af:.1f}% lower than the Gaussian RBF KAN\non the sharp transition  (KAN {kan_m:.3f}  A-HKAN-r2 {ah_m:.3f}  AF-HKAN-r2 {af_m:.3f}, 5 seeds)', fontsize=12, fontweight='bold')
    out = OUTPUT_FIG / 'fig1.png'
    savefig(fig, out)
    plt.close(fig)
    return out
if __name__ == '__main__':
    run()
