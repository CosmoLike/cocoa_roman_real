# emultrf patch for the DC1 data-vector emulators

The DC1 emulators need changes to the emulator code of
[CosmoLike/emulators_code](https://github.com/CosmoLike/emulators_code),
which Cocoa installs at `external_modules/code/emulators/emultrf` (Cocoa v5.11
installs tag **v5.00**, commit `001b083`). Until these changes are merged
there, they ship here in two forms:

| Path | Use |
|---|---|
| `emultraining/`, `emul_cosmic_shear/`, `emul_ggl/`, `emul_wtheta/` | the full patched files, based on emulators_code **72e2d2f** |
| `emultrf_dc1_72e2d2f.patch` | the same changes as a git patch against 72e2d2f |
| `emultrf_dc1_main_8bd3c75.patch` | the changes rebased onto emulators_code **v5.00** (`001b083`), the version Cocoa v5.11 installs |

The rebased patch was made against `8bd3c75` of
[SBU-COSMOLIKE/emulators_code](https://github.com/SBU-COSMOLIKE/emulators_code),
which gives the file its name. Every file it touches is identical in v5.00, so
it applies cleanly there.

## Which one to use

- **Reproduce the released models / training data exactly:** use 72e2d2f, the
  version that generated the DC1 training data and trained the released models.

  ```bash
  cd $ROOTDIR/external_modules/code/emulators/emultrf
  git checkout 72e2d2f
  git apply $ROOTDIR/projects/roman_real/emultrf_patch/emultrf_dc1_72e2d2f.patch
  ```

- **The emultrf that Cocoa installs (v5.00):** use the rebased patch.

  ```bash
  cd $ROOTDIR/external_modules/code/emulators/emultrf
  git apply $ROOTDIR/projects/roman_real/emultrf_patch/emultrf_dc1_main_8bd3c75.patch
  ```

  In v5.00, `dataset_generator_lensing.py` samples differently from 72e2d2f:
  10 walkers per dimension, 10% burn-in, and a random subset of unique samples
  instead of thinning. The rebased patch only adds the `3x2` probe there.
  Newly generated training data will therefore not be distributed exactly like
  the data the released models were trained on.

Running a chain with the released models only needs the `emul_*` changes;
those apply identically to both versions.

## What the patch changes

**Inference (`emul_cosmic_shear`, `emul_ggl`, `emul_wtheta`)**
- `MLA: 'MLP'` option: loads `ResMLP` models (added to each `emulator.py`).
  This is the architecture of the released DC1 models.
- Checks the yaml `ord` against the `train_params` stored in the `.h5`, and
  raises an error if the parameter order differs from training.
- Warns when a parameter is more than 5σ (of the training samples) from the
  training mean, i.e. the emulator is extrapolating.
- Prints a message when the requested device (e.g. `cuda`) is not available
  and it falls back to another device.
- Supports an optional `dv_mask` in the `.h5`. Clear errors for unknown `MLA`.

**Training (`emultraining/train_emulator.py`)**
- Fixes: the committed version did not parse; `--save_losses False` and
  `--mask False` were read as True; the final test step ran the whole training
  set through the network in one call (CUDA out of memory); the parameter
  header could not be found in files that start with `# Uniform Sampling`.
- New options: `--probe` (required), `--val_fraction`, and `--data_path`
  (overrides `training_data_path` in the yaml). `--root` and `--fileroot`
  are now optional and unused.
- Training: shuffles the training set each epoch; saves the weights with the
  lowest validation loss rather than the last epoch; drops failed (all-zero)
  data vectors; does the covariance eigendecomposition in float64.
- Reports Δχ² quantiles on the test set, plus the mean Δχ² on the validation
  and training sets. Losses are written next to the model
  (`<model>_losses.txt`) rather than to `./losses.txt`.
- `CNNMLP` architecture in `emultraining/emulator.py`. It can be trained, but
  the `emul_*` theories cannot load it yet.

**Data generation (`emultraining/dataset_generator_lensing.py`)**
- `probe: '3x2'`: generates full 3x2pt data vectors (all three probes at once).
- 72e2d2f only:
  - fixes a crash in the single-process path when a cosmology fails;
  - runs enough MCMC steps that the requested `--nparams` survive burn-in
    (previously 1e6 requested gave about 7e5);
  - prints checkpoint progress.

The released models were trained with the earlier version of
`train_emulator.py`, before these training fixes: final-epoch weights,
unshuffled batches, and `--val_fraction 0.2`. Retraining with the patched
script is not expected to reproduce them bit for bit.
