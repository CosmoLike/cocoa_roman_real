"""Maintainer tool for replacing the frozen test reference.

These modes replace the inputs or predictions used by the tests.
Review the generated values before committing them.
The implementation lives in cosmolike_core/shared_test_units/freeze.py.

From Cocoa/ with the Cocoa environment active:
    python projects/roman_real/tests/generate_frozen_reference.py --overwrite

Maintainer modes:
  --overwrite                     rebuild and pin the frozen reference
  --tatt-masks                    rewrite and pin per-mask descriptors
  --baryons                       regenerate and pin feedback vectors
  --refreeze EXAMPLE              refreeze one example from its declared source YAML
  --nmodels [EXAMPLE ...] [--mpi] compute stored N-models vectors
                                  (--changed-rows: changed points only)
  --nmodels-focused example2 [--mpi]  add the 25 focused reference vectors
  --write-focused-draws example2  draw and pin the focused point table
  --replace-nmodels-rows example2 replace broad rows outside SIGMA8_WINDOW
  --draw-nmodels-gaussians example2 draw Gaussian-prior columns
  --draw-nmodels-points example2  draw and pin the broad point table
  --halo                          rebuild and pin the halo reference
  --write-baseline-yamls          create the baseline copies once
"""

import os

# The references must be produced under the same OpenMP thread count
# the tests enforce, and before any cobaya/cosmolike import.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import json
import sys
import time

# __file__ is this script's own path; insert(0, ...) puts the tests/
# folder first on the module search path, so the import below finds
# the shim no matter where the script was launched from
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cocoa_test_utils as u

# The data vectors --overwrite regenerates:
# {descriptor dataset: (generating example, TATT flag)}.
VECTORS = {u.TATT_DATASET: ("example2", True)}

# The --mask reruns of the comparison sweeps read one frozen TATT
# dataset descriptor per scale-cut mask: identical to the base TATT
# descriptor except for its mask_file line (the entries of
# cocoa_test_utils.FASTPT_MASK_DATASETS). variant -> (base, mask).
TATT_MASK_VARIANTS = {
    "tatt_roman_real_ones.dataset": ("tatt_roman_real.dataset", "ones.mask"),
}


def generate_halo_reference(stamp):
    """Write frozen/halo_reference.json, the ground truth of test_halo.py.

    The probe grids, configuration and HOD parameters come from test_halo.py,
    so generator and tests describe one state. Probes in
    test_halo.HEAD_DEFECTS would abort the process and are left out (_meta
    records them). Runs inside a --halo-one worker subprocess.

    Arguments:
      stamp = the UTC time string written into the _meta block.

    Returns:
      nothing; frozen/halo_reference.json is written.

    Raises:
      whatever test_halo.build_halo_state raises when the model fails.
    """
    # The halo test defines the probe grid and HOD state. Import it from
    # the data-vector sector; stored reference files remain in tests/frozen/.
    from data_vector import test_halo as th

    t0 = time.time()
    print("freezing the halo.c probes ...", flush=True)
    state = th.build_halo_state()
    probes = th.freeze_probes(state)
    # dict(a, **b) builds one dictionary from a's entries plus b's:
    # the generation record plus the settings the values depend on
    reference = {
        "_meta": dict(
            {
                "generated_utc": stamp,
                "omp_num_threads": os.environ["OMP_NUM_THREADS"],
            },
            **th.frozen_meta(),
        ),
        "probes": probes,
    }
    with open(th.HALO_REFERENCE_FILE, "w") as f:
        # written like the chi2 reference file; json stores the floats
        # in their shortest exact form, so every value round-trips
        # bit for bit
        json.dump(
            reference,
            f,
            indent=2,
            sort_keys=True,
        )
        f.write("\n")
    print(
        f"halo reference: {len(probes)} probes frozen "
        f"({time.time() - t0:.1f}s); left out (current halo.c "
        f"defects): {sorted(th.HEAD_DEFECTS)}",
        flush=True,
    )


def draw_nmodels_points(example):
    """Draw and pin the 50 broad points of the N-random-models check.

    Model m seeds numpy.random.default_rng(137 + m) and draws every box-prior
    parameter uniformly (sorted name order) from the baseline copy of the
    example yaml; Gaussian-prior parameters keep their fiducial. A point
    outside the external priors or above NMODELS_AMPLITUDE_CUT is redrawn, and
    every odd model resets the NMODELS_HOLD parameters to the fiducial.

    Arguments:
      example = a key of NMODELS_POINT_TABLES (example2).

    Returns:
      0; the table is written and its pin set (printed).
    """
    import hashlib
    from pathlib import Path

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior
    from shared_test_units.common import (
        NMODELS_COUNT,
        NMODELS_MAX_DRAWS,
        RANDOM_MODEL_SEED,
        held_parameter,
        largest_amplitude_ratio,
        save_npz_deterministic,
    )
    from shared_test_units.suites import nmodels_current_info

    # Step 0: the live prior and fiducial of the example
    info, fiducial = nmodels_current_info(u=u, example=example)
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    names = sorted(prior.params)
    hold = u.NMODELS_HOLD
    cut = u.NMODELS_AMPLITUDE_CUT

    def draw(rng):
        point = {}
        for name in names:
            box = info["params"][name]["prior"]
            if "min" in box and "max" in box:
                point[name] = float(rng.uniform(box["min"], box["max"]))
            else:
                point[name] = float(fiducial[name])
        return point

    def rejected(point):
        if cut is not None and largest_amplitude_ratio(point, fiducial) > cut:
            return True
        row = np.array([point[name] for name in prior.params], dtype=float)
        return not np.isfinite(prior.logps(x=row)).all()

    # Steps 1-4: one generator per model, redraws from the same generator
    seeds = RANDOM_MODEL_SEED + np.arange(NMODELS_COUNT, dtype=np.int64)
    values = np.empty((NMODELS_COUNT, len(names)))
    held = np.zeros(NMODELS_COUNT, dtype=bool)
    for m in range(NMODELS_COUNT):
        rng = np.random.default_rng(int(seeds[m]))
        point = draw(rng)
        draws = 1
        while rejected(point):
            if draws >= NMODELS_MAX_DRAWS:
                raise RuntimeError(f"model {m}: no draw inside the priors and cuts")
            point = draw(rng)
            draws += 1
        if hold is not None and 1 == m % 2:
            held[m] = True
            for name in names:
                if held_parameter(name, hold):
                    point[name] = float(fiducial[name])
        values[m] = [point[name] for name in names]

    # The source record: the yaml the prior comes from
    source = Path(u.TESTS_DIR).parent / u.EXAMPLES[example]["provenance"]
    data = source.read_bytes()
    revision = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    proposal = (
        f"Fresh draws from the {source.name} prior with "
        f"default_rng({RANDOM_MODEL_SEED} + m), m = 0..{NMODELS_COUNT - 1}: "
        "uniform box-prior parameters, Gaussian nuisance coordinates fixed at "
        f"the fiducial, odd models hold {', '.join(hold)}, external priors and "
        f"amplitude cut {cut}; rejected draws are redrawn from the same "
        "generator. No archive rows are retained."
    )
    table, _ = u.NMODELS_POINT_TABLES[example]
    path = Path(u.TESTS_DIR) / table
    save_npz_deterministic(path, {
        "names": np.array(names),
        "values": values,
        "held": held,
        "seeds": seeds,
        "source_rows": np.arange(NMODELS_COUNT, dtype=np.int64),
        "source_sha256": np.array(hashlib.sha256(data).hexdigest()),
        "source_revision": np.array(revision),
        "original_seeds": seeds.copy(),
        "replacement": np.zeros(NMODELS_COUNT, dtype=bool),
        "proposal": np.array(proposal),
    })
    print(f"Wrote {path}: {NMODELS_COUNT} rows, {len(names)} columns, "
          f"{int(held.sum())} held", flush=True)
    u.write_focused_pin(table, u.sha256_of(str(path)))
    return 0


if "__main__" == __name__:
    sys.exit(
        u.freeze_main(
            u,
            script_file=__file__,
            usage=__doc__,
            vectors=VECTORS,
            mask_variants=TATT_MASK_VARIANTS,
            draw_nmodels_points=draw_nmodels_points,
            extra_steps=((
                "--halo",
                "--halo-one",
                True,
                generate_halo_reference,
            ),),
        ),
    )
