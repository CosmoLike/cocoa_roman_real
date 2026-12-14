#!/usr/bin/env python3
# Plot coverage of 3x2pt training/test over cosmological & systematics parameters.
# Combines all three emulators (CS + GGL + GC) and the full masked covariance.
#
# Run from ROOTDIR (cocoa_sbu/Cocoa/):
#   source start_roman_real.sh
#   python projects/roman_real/scripts/PLOT_COVERAGE.py
#
# Output: projects/roman_real/chains/coverage_TEMP_N.png

import os
import importlib.util
import numpy as np
import h5py
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from getdist import loadMCSamples
import getdist.densities as gdens

# ── GENERAL PLOT OPTIONS ─────────────────────────────────────────────────────
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
matplotlib.rcParams['xtick.bottom'] = True
matplotlib.rcParams['xtick.top'] = False
matplotlib.rcParams['ytick.right'] = False
matplotlib.rcParams['axes.edgecolor'] = 'black'
matplotlib.rcParams['axes.linewidth'] = '1.0'
matplotlib.rcParams['axes.labelsize'] = 'medium'
matplotlib.rcParams['axes.grid'] = True
matplotlib.rcParams['grid.linewidth'] = '0.0'
matplotlib.rcParams['grid.alpha'] = '0.18'
matplotlib.rcParams['grid.color'] = 'lightgray'
matplotlib.rcParams['legend.labelspacing'] = 0.77
matplotlib.rcParams['savefig.bbox'] = 'tight'
matplotlib.rcParams['savefig.format'] = 'png'

# ── PATHS ─────────────────────────────────────────────────────────────────────
ROOTDIR = os.environ['ROOTDIR']
TEST_PARAMS = os.path.join(ROOTDIR, 'projects/roman_real/chains/dc1_params_3x2pt_val_3x2_256.1.txt')
#TEST_PARAMS = os.path.join(ROOTDIR, 'projects/roman_real/chains/dc1_params_cs_test_cs_128.1.txt')

OUT_PNG = os.path.join(ROOTDIR, 'projects/roman_real/chains/coverage_256.png')

# Set to a getdist-compatible MCMC chain prefix to overplot 68%/95% contours,
# or None to skip contours.
CHAIN_PATH = None
#CHAIN_PATH = '/groups/behroozi/hbowden/cocoa/Cocoa/projects/roman_real/chains/dc1_exp'
#CHAIN_PATH = '/groups/behroozi/hbowden/cocoa_sbu/Cocoa/projects/roman_real/chains/EXAMPLE_EMUL_MCMC2_DC1'

ANALYSIS_SETTINGS = {
    'smooth_scale_1D': 0.35,
    'smooth_scale_2D': 0.35,
    'ignore_rows': '0.5',
    'range_confidence': '0.01',
}

# ── HEATMAP PARAMETER SELECTION ───────────────────────────────────────────────
PLOT_NAMES = ['As_1e9', 'ns', 'H0', 'omegab', 'omegam']
COSMO_COLS = list(range(2, 7))   # columns in raw params for the 5 cosmo params

LABELS = {
    'As_1e9':  r'$A_s \times 10^9$',
    'ns':      r'$n_s$',
    'H0':      r'$H_0$',
    'omegab':  r'$\Omega_\mathrm{b}$',
    'omegam':  r'$\Omega_\mathrm{m}$',
}

# ── DEVICE ────────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')


# ── LOAD DATA ────────────────────────────────────────────────────────────
print('Loading data...')
params_raw   = np.loadtxt(TEST_PARAMS, comments='#')
N = params_raw.shape[0]

params_cosmo = params_raw[:, COSMO_COLS].astype(np.float32)  # (N, 5) for heatmap axes
print(f'Test set: {N} samples')


# ── HEATMAP HELPERS ───────────────────────────────────────────────────────────
def make_heatmap(x, y, bins):
    xe = np.linspace(x.min(), x.max(), bins + 1)
    ye = np.linspace(y.min(), y.max(), bins + 1)
    Z, _, _ = np.histogram2d(x, y, bins=[xe, ye])
    Z = Z.T  # (y_bins, x_bins) for imshow origin='lower'
    Z[Z == 0] = np.nan
    return xe, ye, Z


# ── BUILD HEATMAP ─────────────────────────────────────────────────────────────
n = len(PLOT_NAMES)

bounds = {name: [params_cosmo[:, k].min(), params_cosmo[:, k].max()]
          for k, name in enumerate(PLOT_NAMES)}

CMAP     = 'viridis'
BINS_2D  = 50

# Precompute heatmaps (counts) and derive a consistent global colormap scale
heatmap_cache = {}
for _i in range(n):
    for _j in range(n):
        if _i > _j:
            heatmap_cache[(_i, _j)] = make_heatmap(
                params_cosmo[:, _j], params_cosmo[:, _i], BINS_2D)
vmax_counts = max(np.nanmax(Z) for (_, _, Z) in heatmap_cache.values()) if heatmap_cache else 1
norm = mcolors.Normalize(vmin=0, vmax=vmax_counts)

# ── LOAD CHAIN DATA FOR CONTOURS ─────────────────────────────────────────────
chain_data = None
if CHAIN_PATH is not None:
    print(f'Loading chain from {CHAIN_PATH}...')
    try:
        chain_data = loadMCSamples(CHAIN_PATH, settings=ANALYSIS_SETTINGS)
        print('Chain loaded.')
    except Exception as e:
        print(f'Could not load chain: {e}')

print('Building heatmap panels...')
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14

fig, axs = plt.subplots(n, n, figsize=(12, 12), sharex='col')
img_ref = None

for i in range(n):
    for j in range(n):
        ax = axs[i][j]
        name_i = PLOT_NAMES[i]
        name_j = PLOT_NAMES[j]

        if i < j:
            ax.axis('off')
            continue

        if i == j:
            ax.axis('off')
            continue
        else:
            xe, ye, Z = heatmap_cache[(i, j)]
            img_ref = ax.imshow(
                Z, aspect='auto', origin='lower', cmap=CMAP, norm=norm,
                extent=(bounds[name_j][0], bounds[name_j][1],
                        bounds[name_i][0], bounds[name_i][1]))
            ax.xaxis.set_ticks_position('both')
            ax.yaxis.set_ticks_position('both')

            if chain_data is not None:
                try:
                    density = chain_data.get2DDensity(name_j, name_i)
                    Xc, Yc  = np.meshgrid(density.x, density.y)
                    Zc      = density.P
                    contour_levels = gdens.getContourLevels(Zc, [0.68, 0.95])
                    ax.contour(Xc, Yc, Zc, levels=contour_levels[::-1],
                               colors='k', linewidths=2)
                except Exception as e:
                    print(f'Could not plot contours for {name_i} vs {name_j}: {e}')

        ax.set_xlim(bounds[name_j])
        ax.set_ylim(bounds[name_i])
        ax.tick_params(direction='in')

        if j != 0 and i != j:
            ax.yaxis.set_ticklabels([])
        if i == n - 1:
            ax.set_xlabel(LABELS[name_j], fontsize=18)
        if j == 0 and i != 0:
            ax.set_ylabel(LABELS[name_i], fontsize=18)

# Colorbar
if img_ref is not None:
    cbar_ax = fig.add_axes([0.8, 0.30, 0.035, 0.55])
    cbar    = fig.colorbar(img_ref, cax=cbar_ax)
    cbar.set_label(r'Samples per bin', size=20)
    cbar.ax.tick_params(labelsize=16)

plt.subplots_adjust(wspace=0, hspace=0, right=0.85)
fig.savefig(OUT_PNG, dpi=300, bbox_inches='tight')
print(f'Saved {OUT_PNG}')