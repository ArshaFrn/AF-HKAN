from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
ORDER_STYLE = {1: dict(color='black', linestyle='--', linewidth=1.8, label='$r=1$'), 2: dict(color='green', linestyle='-.', linewidth=1.8, label='$r=2$'), 3: dict(color='red', linestyle=':', linewidth=2.0, label='$r=3$'), 5: dict(color='purple', linestyle='-', linewidth=1.8, label='$r=5$')}
MODEL_COLOR = {'KAN': 'red', 'A-HKAN-r2': '#d62728', 'A-HKAN-r3': '#c71585', 'A-HKAN-r5': '#c71585', 'A-HKAN-soft': 'crimson', 'AF-HKAN-r2': '#1f77b4', 'AF-HKAN-r3': '#17becf', 'AF-HKAN-r5': '#17becf', 'Sine-KAN': '#1f9ed6', 'BSpline-KAN': '#f0a202', 'Fourier-KAN': '#2ca02c', 'Wavelet-KAN': '#8c8c00', 'ReLU-KAN': '#8c6d4f', 'smooth': 'black', 'heterogeneous': 'crimson', 'sharp': 'darkorange', 'gaussian': '#4c78a8', 'laplacian': '#e45756', 'sigmoid': '#54a24b', 'cauchy': '#f58518'}
MODEL_LINESTYLE = {'KAN': '--', 'A-HKAN-r2': '-', 'A-HKAN-r3': '-', 'A-HKAN-r5': '-', 'AF-HKAN-r2': '--', 'AF-HKAN-r3': '--', 'AF-HKAN-r5': '--'}
FMRI_BOLD = dict(color='0.72', lw=0.55, zorder=1, label='Raw BOLD', alpha=0.95)
FMRI_EVENT_COLOR = '#e74c3c'
FMRI_EVENT_VLINE = dict(color='#f5a26f', linestyle='--', linewidth=1.0, alpha=0.9, zorder=3)
FMRI_THETA1 = '#2ca02c'
FMRI_THETA2 = '#7b2cbf'
FMRI_THRESH = dict(color='#e74c3c', linestyle=':', linewidth=1.35, zorder=4)
FMRI_ROI_COLORS = ('#d62728', '#1f77b4', '#2ca02c')
CONN_CMAP = 'RdBu_r'
CONN_GOLD = 0.4
CONN_LABELS_PAPER = ('Visual_1', 'Visual_2', 'Assoc_1', 'Assoc_2', 'DMN_1', 'DMN_2')
CONN_LABELS_SHORT = ('V1', 'V2', 'A1', 'A2', 'D1', 'D2')
SW_BAR = '#1f77b4'
THETA1_BAR = '#e35f62'
THETA2_BAR = '#7b2cbf'
BEST_MARKER = dict(marker='*', color='gold', markersize=18, zorder=10, markeredgecolor='k', markeredgewidth=0.4)
TRAIN_POINTS = dict(c='0.55', s=18, alpha=0.5, zorder=1, linewidths=0.0)
TRUE_LINE = dict(color='black', linestyle='-', linewidth=2.0, zorder=2)
CRITICAL_FACE = '#f8c8d0'
CRITICAL_EDGE = 'none'
DISC_LINE = dict(color='red', linestyle='--', linewidth=1.3, zorder=3)

def apply_style() -> None:
    mpl.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 11, 'axes.titlesize': 11, 'axes.labelsize': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8, 'axes.grid': True, 'grid.alpha': 0.3, 'grid.linestyle': '--', 'axes.linewidth': 0.8, 'lines.linewidth': 1.6, 'legend.frameon': False, 'figure.dpi': 120, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'pdf.compression': 6})

def paper_grid(ax: plt.Axes) -> None:
    ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)

def paper_legend(ax: plt.Axes, **kwargs) -> None:
    kw = dict(fontsize=8, frameon=False, loc='best')
    kw.update(kwargs)
    ax.legend(**kw)

def figure_legend(fig: plt.Figure, handles, labels, ncol: int=4, y: float=0.0, fontsize: float=10) -> None:
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False, fontsize=fontsize, prop={'family': 'serif', 'weight': 'bold', 'size': fontsize}, handlelength=2.0, columnspacing=1.3, labelcolor='0.05')

def event_triangles(ax, x, y, label: str | None=None) -> None:
    ax.scatter(x, y, marker='v', s=42, c=FMRI_EVENT_COLOR, edgecolors='k', linewidths=0.35, zorder=8, label=label)

def mark_event_vlines(ax, times) -> None:
    for ti in times:
        ax.axvline(ti, **FMRI_EVENT_VLINE)

def savefig(fig: plt.Figure, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f'saved {path}')
    pdf_dir = path.parent / 'PDFs'
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = pdf_dir / f'{path.stem}.pdf'
    fig.savefig(pdf_path, format='pdf', bbox_inches='tight', pad_inches=0.02)
    print(f'saved {pdf_path}')

def panel_label(ax: plt.Axes, letter: str, x: float=0.02, y: float=0.98) -> None:
    ax.text(x, y, f'({letter})', transform=ax.transAxes, fontsize=11, fontweight='bold', va='top', ha='left', bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.8), zorder=20)

def shade_critical(ax: plt.Axes, x0: float, x1: float) -> None:
    ax.axvspan(x0, x1, facecolor=CRITICAL_FACE, edgecolor=CRITICAL_EDGE, alpha=0.55, zorder=0)

def gold_star(ax: plt.Axes, x: float, y: float) -> None:
    ax.plot([x], [y], **BEST_MARKER)

def annotate_best(ax: plt.Axes, text: str, loc: str='upper right') -> None:
    ax.text(0.98 if 'right' in loc else 0.02, 0.96 if 'upper' in loc else 0.05, text, transform=ax.transAxes, ha='right' if 'right' in loc else 'left', va='top' if 'upper' in loc else 'bottom', fontsize=8, bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='0.7', alpha=0.9))

def moving_mean(values, window: int=5):
    x = np.asarray(values, dtype=float)
    if len(x) < window:
        return x
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode='same')
SURFACE_CMAP = 'viridis'
SURFACE_VIEW = dict(elev=24, azim=130)
SURFACE_ZLIM = {'Additive': (-2.0, 2.0), 'Sharp+Smooth': (-1.5, 1.5), 'Polynomial+Sin': (-10.0, 10.0)}

def style_3d_surface(ax, zlim: tuple[float, float]) -> None:
    ax.view_init(**SURFACE_VIEW)
    ax.set_xlim(0.0, 2.0 * np.pi)
    ax.set_ylim(0.0, 2.0 * np.pi)
    ax.set_zlim(*zlim)
    ax.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax.set_yticks([0, 1, 2, 3, 4, 5, 6])
    if zlim[1] <= 2.01:
        step = 0.5 if zlim[1] > 1.6 else 0.5
        zticks = np.arange(zlim[0], zlim[1] + 1e-09, step)
        ax.set_zticks(zticks)
    else:
        ax.set_zticks([-10, -7.5, -5, -2.5, 0, 2.5, 5, 7.5, 10])
    ax.set_xlabel('$x_1$', fontsize=9, labelpad=2)
    ax.set_ylabel('$x_2$', fontsize=9, labelpad=2)
    ax.set_zlabel('')
    ax.tick_params(axis='both', labelsize=7, pad=0)
    ax.tick_params(axis='z', labelsize=7, pad=0)
    try:
        ax.set_box_aspect((1.0, 1.0, 0.7))
    except (AttributeError, TypeError):
        pass
    ax.xaxis.pane.fill = True
    ax.yaxis.pane.fill = True
    ax.zaxis.pane.fill = True
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor((0.55, 0.55, 0.55, 1.0))
        axis._axinfo['grid']['color'] = (0.55, 0.55, 0.55, 0.55)
        axis._axinfo['grid']['linewidth'] = 0.6
    ax.grid(True)

def roi_grid_8x8(values: np.ndarray) -> np.ndarray:
    g = np.full(64, np.nan, dtype=float)
    v = np.asarray(values, dtype=float).ravel()
    n = min(57, v.size)
    g[:n] = v[:n]
    return g.reshape(8, 8)

def conn_heatmap(ax, matrix: np.ndarray, labels, vmin: float=-1.0, vmax: float=1.0, gold: float=CONN_GOLD, cbar: bool=True, cbar_label: str='', annotate: bool=True):
    import seaborn as sns
    M = np.asarray(matrix, dtype=float)
    kwargs = dict(cmap=CONN_CMAP, center=0.0, vmin=vmin, vmax=vmax, xticklabels=list(labels), yticklabels=list(labels), square=True, cbar=cbar, annot=annotate, fmt='.2f', annot_kws={'size': 7}, linewidths=0.5, linecolor='0.85')
    if cbar:
        kwargs['cbar_kws'] = {'shrink': 0.72, 'label': cbar_label, 'pad': 0.02} if cbar_label else {'shrink': 0.72, 'pad': 0.02}
    sns.heatmap(M, ax=ax, **kwargs)
    n = M.shape[0]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if abs(M[i, j]) > gold:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, edgecolor='gold', lw=1.4, zorder=5))
    ax.tick_params(axis='x', rotation=45, labelsize=8)
    ax.tick_params(axis='y', rotation=0, labelsize=8)

def plot_paper_surface(ax, x1: np.ndarray, x2: np.ndarray, z: np.ndarray, zlim: tuple[float, float]) -> None:
    xd = np.asarray(x1, dtype=float) + np.pi
    yd = np.asarray(x2, dtype=float) + np.pi
    zd = np.asarray(z, dtype=float)
    ax.plot_surface(xd, yd, zd, cmap=SURFACE_CMAP, vmin=zlim[0], vmax=zlim[1], rstride=1, cstride=1, linewidth=0.08, edgecolors='white', antialiased=True, shade=True)
    style_3d_surface(ax, zlim)
