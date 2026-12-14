#!/usr/bin/env python3
# Plot full 3x2pt dchi2 heatmap over cosmological parameters.
# Combines all three emulators (CS + GGL + GC) and the full masked covariance.
#
# Lower-triangular grid: off-diagonal panels show median dchi2 as a 2D heatmap
# over pairs of cosmological parameters; diagonal panels show median dchi2 vs
# each parameter individually.  Optional MCMC chain contours can be overlaid.
#
# Run from ROOTDIR (the Cocoa root directory):
#   source start_roman_real.sh
#   python projects/roman_real/scripts/EXAMPLE_PLOT_EMU_HEATMAP_3X2PT.py
#
# Output: projects/roman_real/chains/dc1_3x2pt_MLP_heatmap.png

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
matplotlib.rcParams['savefig.format'] = 'pdf'

# ── PATHS ─────────────────────────────────────────────────────────────────────
ROOTDIR = os.environ['ROOTDIR']

CS_PT  = os.path.join(ROOTDIR, 'projects/roman_real/emulators/nla_cosmic_shear/dc1_cs_MLP.pt')
CS_H5  = os.path.join(ROOTDIR, 'projects/roman_real/emulators/nla_cosmic_shear/dc1_cs_MLP.h5')

GGL_PT = os.path.join(ROOTDIR, 'projects/roman_real/emulators/nla_ggl/dc1_ggl_MLP.pt')
GGL_H5 = os.path.join(ROOTDIR, 'projects/roman_real/emulators/nla_ggl/dc1_ggl_MLP.h5')

GC_PT  = os.path.join(ROOTDIR, 'projects/roman_real/emulators/nla_wtheta/dc1_gc_MLP.pt')
GC_H5  = os.path.join(ROOTDIR, 'projects/roman_real/emulators/nla_wtheta/dc1_gc_MLP.h5')

EMU_PY = os.path.join(ROOTDIR, 'external_modules/code/emulators/emultrf/emultraining/emulator.py')

# directory with the test data (default projects/roman_real/chains; override with EMU_DATA_PATH)
DATA_DIR    = os.environ.get('EMU_DATA_PATH', os.path.join(ROOTDIR, 'projects/roman_real/chains'))
TEST_DV     = os.path.join(DATA_DIR, 'dc1_3x2pt_dvs_test_3x2_256.npy')
TEST_PARAMS = os.path.join(DATA_DIR, 'dc1_params_3x2pt_test_3x2_256.1.txt')

MASK_FILE = os.path.join(ROOTDIR, 'external_modules/data/roman_real/dc1_challenge1.mask')
COV_FILE  = os.path.join(ROOTDIR, 'external_modules/data/roman_real/cov_dc1')

OUT_PDF = os.path.join(ROOTDIR, 'projects/roman_real/chains/dc1_3x2pt_MLP_heatmap.pdf')

# Set to a getdist-compatible MCMC chain prefix to overplot 68%/95% contours,
# or None to skip contours.
CHAIN_PATH = os.path.join(ROOTDIR, 'projects/roman_real/chains/EXAMPLE_EMUL_MCMC_DC1')

ANALYSIS_SETTINGS = {
    'smooth_scale_1D': 0.35,
    'smooth_scale_2D': 0.4,
    'ignore_rows': '0.25',
    'range_confidence': '0.01',
}

# ── 3x2pt DATA VECTOR LAYOUT ──────────────────────────────────────────────────
CS_SLICE = slice(0,1080)
GGL_SLICE = slice(1080, 1995)
GC_SLICE  = slice(1995, 2115)
TOTAL_DIM = 2115

# ── INPUT PARAMETER COLUMNS (from shared test .1.txt) ─────────────────────────
# cols: weight(0), lnp(1), As_1e9(2), ns(3), H0(4), omegab(5), omegam(6),
#       DZ_S1..S8(7-14), A1_1(15), A1_2(16), B1_1..B1_8(17-24), chi2*(25)
CS_COLS  = list(range(2, 17))
GGL_COLS = list(range(2, 25))
GC_COLS  = list(range(2, 15)) + list(range(17, 25))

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

# ── LOAD emulator.py ──────────────────────────────────────────────────────────
spec    = importlib.util.spec_from_file_location('emulator', EMU_PY)
emu_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(emu_mod)
ResMLP  = emu_mod.ResMLP

# ── HELPER: load one ResMLP emulator ─────────────────────────────────────────
def load_emulator(pt_path, h5_path, input_dim, output_dim, int_dim):
    model = ResMLP(input_dim=input_dim, output_dim=output_dim,
                   int_dim_res=int_dim).to(device)
    model.load_state_dict(torch.load(pt_path, map_location=device, weights_only=False))
    model.eval()
    with h5py.File(h5_path, 'r', locking=False) as fh:
        X_mean   = torch.Tensor(fh['sample_mean'][:]).to(device)
        X_std    = torch.Tensor(fh['sample_std'][:]).to(device)
        Y_mean   = torch.Tensor(fh['dv_fid'][:]).to(device)
        dv_evals = torch.Tensor(fh['dv_evals'][:]).to(device)
        dv_evecs = torch.Tensor(fh['dv_evecs'][:]).to(device)
    inv_dv_evecs = torch.linalg.inv(dv_evecs)
    return model, X_mean, X_std, Y_mean, dv_evals, inv_dv_evecs

# ── HELPER: batch predict ────────────────────────────────────────────────────
def batch_predict(model, X_mean, X_std, Y_mean, dv_evals, inv_dv_evecs,
                  params_np, batch_size=512):
    all_preds = []
    X_all = torch.tensor(params_np, dtype=torch.float32, device=device)
    for start in range(0, len(X_all), batch_size):
        X_batch = X_all[start:start+batch_size]
        with torch.no_grad():
            X_norm = torch.nan_to_num((X_batch - X_mean) / X_std, nan=0.0)
            M_pred = model(X_norm)
        dv_pred = ((M_pred * dv_evals) @ inv_dv_evecs + Y_mean)
        all_preds.append(dv_pred.cpu().numpy())
    return np.concatenate(all_preds, axis=0)

# ── LOAD EMULATORS ───────────────────────────────────────────────────────────
print('Loading CS  emulator...')
cs_model,  cs_xm,  cs_xs,  cs_ym,  cs_evals,  cs_invevecs  = load_emulator(
    CS_PT,  CS_H5,  input_dim=15,  output_dim=1080, int_dim=512)

print('Loading GGL emulator...')
ggl_model, ggl_xm, ggl_xs, ggl_ym, ggl_evals, ggl_invevecs = load_emulator(
    GGL_PT, GGL_H5, input_dim=23,  output_dim=915,  int_dim=1024)

print('Loading GC  emulator...')
gc_model,  gc_xm,  gc_xs,  gc_ym,  gc_evals,  gc_invevecs  = load_emulator(
    GC_PT,  GC_H5,  input_dim=21,  output_dim=120,  int_dim=1024)
print('All emulators loaded.')

# ── LOAD MASK ────────────────────────────────────────────────────────────────
mask_raw     = np.loadtxt(MASK_FILE)
mask_vals    = mask_raw[np.argsort(mask_raw[:, 0]), 1]
unmasked     = mask_vals.astype(bool)
unmasked_idx = np.where(unmasked)[0]
N_MASK       = unmasked_idx.size
print(f'Unmasked elements: {N_MASK}/2115')

# ── LOAD TEST DATA ────────────────────────────────────────────────────────────
print('Loading test data...')
dv_test_full = np.load(TEST_DV)
params_raw   = np.loadtxt(TEST_PARAMS, comments='#')
N = dv_test_full.shape[0]

params_cs    = params_raw[:, CS_COLS ].astype(np.float32)
params_ggl   = params_raw[:, GGL_COLS].astype(np.float32)
params_gc    = params_raw[:, GC_COLS ].astype(np.float32)
params_cosmo = params_raw[:, COSMO_COLS].astype(np.float32)  # (N, 5) for heatmap axes
print(f'Test set: {N} samples')

# ── BATCH-PREDICT ALL THREE PROBES ────────────────────────────────────────────
print('Running CS  emulator...')
dv_cs_pred  = batch_predict(cs_model,  cs_xm,  cs_xs,  cs_ym,  cs_evals,  cs_invevecs,  params_cs)
print('Running GGL emulator...')
dv_ggl_pred = batch_predict(ggl_model, ggl_xm, ggl_xs, ggl_ym, ggl_evals, ggl_invevecs, params_ggl)
print('Running GC  emulator...')
dv_gc_pred  = batch_predict(gc_model,  gc_xm,  gc_xs,  gc_ym,  gc_evals,  gc_invevecs,  params_gc)

dv_pred_full = np.zeros((N, TOTAL_DIM), dtype=np.float32)
dv_pred_full[:, CS_SLICE]  = dv_cs_pred
dv_pred_full[:, GGL_SLICE] = dv_ggl_pred
dv_pred_full[:, GC_SLICE]  = dv_gc_pred

diff_masked = (dv_test_full - dv_pred_full)[:, unmasked_idx]   # (N, 1950)

# ── BUILD FULL MASKED COVARIANCE (1950 × 1950) ───────────────────────────────
print('Loading cov_dc1 and building masked covariance...')
cov_data = np.loadtxt(COV_FILE, comments='#')
i_idx = cov_data[:, 0].astype(int)
j_idx = cov_data[:, 1].astype(int)
vals  = cov_data[:, 8] + cov_data[:, 9]

compact_map = np.full(TOTAL_DIM, -1, dtype=int)
compact_map[unmasked_idx] = np.arange(N_MASK)

sel = (compact_map[i_idx] >= 0) & (compact_map[j_idx] >= 0) & (i_idx <= j_idx)
ci = compact_map[i_idx[sel]]
cj = compact_map[j_idx[sel]]
cov_masked = np.zeros((N_MASK, N_MASK))
cov_masked[ci, cj] = vals[sel]
cov_masked = cov_masked + cov_masked.T - np.diag(np.diag(cov_masked))

print('Inverting masked covariance...')
inv_cov_masked = np.linalg.inv(cov_masked)
print('Covariance ready.')

# ── COMPUTE 3x2pt dchi2 ──────────────────────────────────────────────────────
print('Computing delta-chi2...')
tmp   = diff_masked @ inv_cov_masked
dchi2 = np.einsum('ij,ij->i', tmp, diff_masked)

print(f'dchi2: mean={np.mean(dchi2):.4e}  p90={np.percentile(dchi2,90):.4e}  '
      f'frac>0.2={np.mean(dchi2>0.2):.4f}  frac>1.0={np.mean(dchi2>1.0):.4f}')

# ── HEATMAP HELPERS ───────────────────────────────────────────────────────────
def make_heatmap(x, y, z, bins):
    xe = np.linspace(x.min(), x.max(), bins + 1)
    ye = np.linspace(y.min(), y.max(), bins + 1)
    Z  = np.full((bins, bins), np.nan)
    for i in range(bins):
        for j in range(bins):
            sel = (x >= xe[j]) & (x < xe[j+1]) & (y >= ye[i]) & (y < ye[i+1])
            if sel.any():
                Z[i, j] = np.median(z[sel])
    return xe, ye, Z

def make_diagonal(x, z, bins):
    xe = np.linspace(x.min(), x.max(), bins + 1)
    y  = np.array([np.median(z[(x >= xe[k]) & (x < xe[k+1])]) if np.any((x >= xe[k]) & (x < xe[k+1])) else np.nan
                   for k in range(bins)])
    return xe[:bins], y

# ── BUILD HEATMAP ─────────────────────────────────────────────────────────────
n = len(PLOT_NAMES)

bounds = {name: [params_cosmo[:, k].min(), params_cosmo[:, k].max()]
          for k, name in enumerate(PLOT_NAMES)}

EXTENTS  = [0.0, 0.7]
CMAP     = 'bwr'
BINS_2D  = 75
BINS_1D  = 75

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
            x_diag, y_diag = make_diagonal(params_cosmo[:, j], dchi2, BINS_1D)
            ax.plot(x_diag, y_diag, color='black', lw=2)
            ax.set_yscale('linear')
            ax.yaxis.tick_right()
            ax.set_ylim(bottom=0)
            ax.set_xlim(bounds[name_j])
            if name_j == 'omegam':
                ax.set_yticks([0.25, 0.5, 0.75, 1.0])
                ax.set_ylim(0,1)
                ax.set_xticks([0.2, 0.3, 0.4])
                ax.set_xlim(0.1,0.41)
            else:
                ax.set_yticks([0.2, 0.4])
                ax.set_ylim(0,0.5)
            if i == 0:
                ax.yaxis.set_label_position('left')
                ax.set_ylabel(r'$\Delta\chi^2$', fontsize=16)
        else:
            xe, ye, Z = make_heatmap(
                params_cosmo[:, j], params_cosmo[:, i], dchi2, BINS_2D)
            norm = mcolors.Normalize(vmin=EXTENTS[0], vmax=EXTENTS[1])
            img_ref = ax.imshow(
                Z, aspect='auto', origin='lower', cmap=CMAP, norm=norm,
                extent=(bounds[name_j][0], bounds[name_j][1],
                        bounds[name_i][0], bounds[name_i][1]))
            ax.set_xlim(bounds[name_j])
            ax.set_ylim(bounds[name_i])
            ax.xaxis.set_ticks_position('both')
            ax.yaxis.set_ticks_position('both')
            if name_i == 'omegam':
                ax.set_ylim(0.1,0.41)
            if name_j == 'As_1e9':
                ax.set_xlim(0.5,4)
            elif name_j == 'H0':
                ax.set_xlim(57,83)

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

        #ax.set_xlim(bounds[name_j])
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
    cbar.set_label(r'$\Delta\chi^2$', size=20)
    cbar.ax.tick_params(labelsize=16)

plt.subplots_adjust(wspace=0, hspace=0, right=0.85)
fig.savefig(OUT_PDF, dpi=300, bbox_inches='tight')
print(f'Saved {OUT_PDF}')
