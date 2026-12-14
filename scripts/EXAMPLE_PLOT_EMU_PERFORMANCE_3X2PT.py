#!/usr/bin/env python3
# Compute and plot dchi2 performance of the combined 3x2pt emulator
# (CS + GGL + GC) on the shared T=256 test set.
#
# Run from ROOTDIR (the Cocoa root directory):
#   source start_roman_real.sh
#   python projects/roman_real/scripts/EXAMPLE_PLOT_EMU_PERFORMANCE_3X2PT.py
#
# Output: projects/roman_real/chains/dc1_3x2pt_MLP_performance.pdf

import os
import importlib.util
import numpy as np
import h5py
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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

OUT_PDF = os.path.join(ROOTDIR, 'projects/roman_real/chains/dc1_3x2pt_MLP_performance.pdf')

# ── 3x2pt DATA VECTOR LAYOUT ──────────────────────────────────────────────────
# CS:  indices [    0, 1080)  — 1080 elements, all unmasked
# GGL: indices [1080, 1995)  — 915 elements,  769 unmasked
# GC:  indices [1995, 2115)  — 120 elements,  101 unmasked
# Total unmasked: 1080 + 769 + 101 = 1950
CS_SLICE  = slice(0,    1080)
GGL_SLICE = slice(1080, 1995)
GC_SLICE  = slice(1995, 2115)
TOTAL_DIM = 2115

# ── INPUT PARAMETER COLUMNS (from shared test .1.txt) ─────────────────────────
# cols: weight(0), lnp(1), As_1e9(2), ns(3), H0(4), omegab(5), omegam(6),
#       DZ_S1..S8(7-14), A1_1(15), A1_2(16), B1_1..B1_8(17-24), chi2*(25)
CS_COLS  = list(range(2, 17))          # 15 params: cosmo + DZ + A1 (no B1)
GGL_COLS = list(range(2, 25))          # 23 params: cosmo + DZ + A1 + B1
GC_COLS  = list(range(2, 15)) + list(range(17, 25))   # 21 params: cosmo + DZ + B1 (no A1)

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
    """Return predicted data vectors (N, output_dim) as numpy float32."""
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
mask_raw  = np.loadtxt(MASK_FILE)                       # (2115, 2)
mask_vals = mask_raw[np.argsort(mask_raw[:, 0]), 1]     # (2115,) sorted by index
unmasked  = mask_vals.astype(bool)                      # True = keep
unmasked_idx = np.where(unmasked)[0]                    # 1950 global indices
N_MASK = unmasked_idx.size
print(f'Unmasked elements: {N_MASK}/2115')

# ── LOAD TEST DATA ────────────────────────────────────────────────────────────
print('Loading test data...')
dv_test_full = np.load(TEST_DV)                   # (10000, 2115)
params_raw   = np.loadtxt(TEST_PARAMS, comments='#')  # (10000, 26)
N = dv_test_full.shape[0]

params_cs  = params_raw[:, CS_COLS ].astype(np.float32)   # (N, 15)
params_ggl = params_raw[:, GGL_COLS].astype(np.float32)   # (N, 23)
params_gc  = params_raw[:, GC_COLS ].astype(np.float32)   # (N, 21)
print(f'Test set: {N} samples')

# ── BATCH-PREDICT ALL THREE PROBES ────────────────────────────────────────────
print('Running CS  emulator...')
dv_cs_pred  = batch_predict(cs_model,  cs_xm,  cs_xs,  cs_ym,  cs_evals,  cs_invevecs,  params_cs)
print('Running GGL emulator...')
dv_ggl_pred = batch_predict(ggl_model, ggl_xm, ggl_xs, ggl_ym, ggl_evals, ggl_invevecs, params_ggl)
print('Running GC  emulator...')
dv_gc_pred  = batch_predict(gc_model,  gc_xm,  gc_xs,  gc_ym,  gc_evals,  gc_invevecs,  params_gc)

# Assemble full 2115-element predicted vectors
dv_pred_full = np.zeros((N, TOTAL_DIM), dtype=np.float32)
dv_pred_full[:, CS_SLICE]  = dv_cs_pred
dv_pred_full[:, GGL_SLICE] = dv_ggl_pred
dv_pred_full[:, GC_SLICE]  = dv_gc_pred

# Residuals (full then mask)
diff_full   = dv_test_full - dv_pred_full                  # (N, 2115)
diff_masked = diff_full[:, unmasked_idx]                   # (N, 1950)

# ── BUILD FULL MASKED COVARIANCE (1950 × 1950) ───────────────────────────────
print('Loading cov_dc1 and building masked covariance (may take a moment)...')
cov_data = np.loadtxt(COV_FILE, comments='#')   # (2302530, 10)
i_idx = cov_data[:, 0].astype(int)
j_idx = cov_data[:, 1].astype(int)
vals  = cov_data[:, 8] + cov_data[:, 9]

# Build a compact index map: global index → compact masked index (-1 if masked)
compact_map = np.full(TOTAL_DIM, -1, dtype=int)
compact_map[unmasked_idx] = np.arange(N_MASK)

# Select entries where both i and j are unmasked, upper triangle only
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
# Vectorised: (N, 1950) @ (1950, 1950) @ (1950, N) → diagonal gives (N,)
tmp    = diff_masked @ inv_cov_masked           # (N, 1950)
dchi2  = np.einsum('ij,ij->i', tmp, diff_masked)  # (N,)

# ── ALSO COMPUTE PER-PROBE dchi2 (diagonal blocks of inv_cov_masked) ─────────
# Map unmasked_idx back to per-probe compact positions
cs_mask_pos  = np.where(unmasked_idx <  1080)[0]                           # in compact
ggl_mask_pos = np.where((unmasked_idx >= 1080) & (unmasked_idx < 1995))[0]
gc_mask_pos  = np.where(unmasked_idx >= 1995)[0]

inv_cov_cs_block  = inv_cov_masked[np.ix_(cs_mask_pos,  cs_mask_pos)]
inv_cov_ggl_block = inv_cov_masked[np.ix_(ggl_mask_pos, ggl_mask_pos)]
inv_cov_gc_block  = inv_cov_masked[np.ix_(gc_mask_pos,  gc_mask_pos)]

def block_chi2(diff_full_all, pos, inv_block):
    d = diff_full_all[:, pos]
    return np.einsum('ij,ij->i', d @ inv_block, d)

dchi2_cs  = block_chi2(diff_masked, cs_mask_pos,  inv_cov_cs_block)
dchi2_ggl = block_chi2(diff_masked, ggl_mask_pos, inv_cov_ggl_block)
dchi2_gc  = block_chi2(diff_masked, gc_mask_pos,  inv_cov_gc_block)

# ── STATISTICS ────────────────────────────────────────────────────────────────
def print_stats(label, arr):
    frac02 = np.mean(arr > 0.2)
    frac10 = np.mean(arr > 1.0)
    print(f'\n--- {label} ({N} samples) ---')
    print(f'  mean   = {np.mean(arr):.4e}')
    print(f'  median = {np.median(arr):.4e}')
    print(f'  p90    = {np.percentile(arr, 90):.4e}')
    print(f'  p99    = {np.percentile(arr, 99):.4e}')
    print(f'  frac > 0.2 = {frac02:.4f}')
    print(f'  frac > 1.0 = {frac10:.4f}')

print_stats('3x2pt dchi2',       dchi2)
print_stats('CS  block dchi2',   dchi2_cs)
print_stats('GGL block dchi2',   dchi2_ggl)
print_stats('GC  block dchi2',   dchi2_gc)

# ── PLOT ──────────────────────────────────────────────────────────────────────
frac_02 = np.mean(dchi2 > 0.2)

fig, ax = plt.subplots(1, 1, figsize=(5.5, 4.5))

# Log-spaced bins for density histogram on log x-axis
bins = np.logspace(np.log10(max(dchi2.min(), 1e-3)),
                   np.log10(dchi2.max()), 100)
ax.hist(dchi2, bins=bins, density=True, histtype='step',
        color='#2d6a9f', lw=1.5,
        label='ResMLP\n3×2pt Emulator')

# Dash-dot vertical line at Δχ²=0.2
ax.axvline(0.2, color='gray', ls='-.', lw=1.2)

# Rotated "Δχ²=0.2" label at the top of the line
# get_xaxis_transform: x in data coords, y in axes coords
ax.text(0.25, 0.5, r'$\Delta\chi^2=0.2$',
        transform=ax.get_xaxis_transform(),
        rotation=90, va='bottom', ha='center',
        color='gray', fontsize=10)

# P(Δχ² > 0.2) annotation to the right of the line
ax.text(0.63, 0.38,
        rf'P($\Delta\chi^2 > 0.2$)' '\n' rf'$={100*frac_02:.2f}\%$',
        transform=ax.transAxes,
        va='center', ha='left', fontsize=10, color='gray')

ax.set_xscale('log')
ax.set_xlim(9e-3,2)
ax.set_xlabel(r'$\Delta\chi^2_{\mathrm{CoCoA - Emu}}$')
ax.set_ylabel(r'$p\left(\Delta\chi^2_{\mathrm{CoCoA - Emu}}\right)$')
ax.legend(fontsize=10, framealpha=0.9, loc='upper right')

fig.tight_layout()
fig.savefig(OUT_PDF)
print(f'\nSaved {OUT_PDF}')
