from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
from configs.common import DOMAIN_2D, EPOCHS, N_PLOT_2D, OUTPUT_FIG, PAPER_AHKAN_2D_MSE, device
from data.synthetic_functions import FUNCTIONS_2D
from experiments.common.train_utils import train_ahkan_2d
from experiments.common.plotting_style import SURFACE_ZLIM, apply_style, plot_paper_surface, savefig
SCENARIO_FORMULA = {'Additive': '$\\sin(x_1)+\\cos(x_2)$', 'Sharp+Smooth': '$\\tanh(3x_1)+0.5\\sin(x_2)$', 'Polynomial+Sin': '$0.3x_1^3-0.2x_2^2+0.5\\sin(x_1)$'}

def _plot_mesh() -> tuple[np.ndarray, np.ndarray]:
    lo, hi = DOMAIN_2D
    axis = np.linspace(lo, hi, N_PLOT_2D)
    return np.meshgrid(axis, axis, indexing='xy')

def run() -> Path:
    apply_style()
    names = list(FUNCTIONS_2D.keys())
    print(f'[fig7] device={device()}  scenarios={names}  epochs={EPOCHS}')
    x1p, x2p = _plot_mesh()
    fits = {}
    fits_af = {}
    truths = {}
    for name, fn in FUNCTIONS_2D.items():
        print(f'[fig7] training A-HKAN-r2 on {name} ...')
        fit = train_ahkan_2d(fn, seed=42, max_order=2, epochs=EPOCHS)
        print(f'[fig7] training AF-HKAN-r2 on {name} ...')
        fit_af = train_ahkan_2d(fn, seed=42, max_order=2, epochs=EPOCHS, fractional_hilbert=True)
        fits[name] = fit
        fits_af[name] = fit_af
        truths[name] = fn(x1p, x2p)
        mse = fit.test_metrics['mse']
        mse_af = fit_af.test_metrics['mse']
        paper = PAPER_AHKAN_2D_MSE[name]
        rel = 100.0 * (paper - mse) / paper
        rel_af = 100.0 * (paper - mse_af) / paper
        print(f'  {name:16s}  A-HKAN MSE {mse:.4f} ({rel:+.1f}% vs AHKAN)  AF-HKAN MSE {mse_af:.4f} ({rel_af:+.1f}% vs AHKAN)  paper AHKAN {paper:.4f}')
    fig = plt.figure(figsize=(13.4, 12.2))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.03, wspace=0.06, hspace=0.22)
    for col, name in enumerate(names):
        zlim = SURFACE_ZLIM[name]
        formula = SCENARIO_FORMULA[name]
        ax = fig.add_subplot(3, 3, col + 1, projection='3d')
        plot_paper_surface(ax, x1p, x2p, truths[name], zlim)
        ax.set_title('Ground Truth\n' + name + '\n' + formula, fontsize=10, pad=8)
        ax = fig.add_subplot(3, 3, col + 4, projection='3d')
        mse = fits[name].test_metrics['mse']
        plot_paper_surface(ax, x1p, x2p, np.asarray(fits[name].y_plot), zlim)
        ax.set_title(f'A-HKAN-r2  MSE={mse:.4f}', fontsize=10, pad=10)
        ax = fig.add_subplot(3, 3, col + 7, projection='3d')
        mse_af = fits_af[name].test_metrics['mse']
        plot_paper_surface(ax, x1p, x2p, np.asarray(fits_af[name].y_plot), zlim)
        ax.set_title(f'AF-HKAN-r2  MSE={mse_af:.4f}', fontsize=10, pad=10)
    out = OUTPUT_FIG / 'fig7.png'
    savefig(fig, out)
    plt.close(fig)
    return out
if __name__ == '__main__':
    run()
