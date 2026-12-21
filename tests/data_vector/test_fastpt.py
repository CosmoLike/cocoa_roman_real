"""Compare CFASTPT and Python FAST-PT: the one-loop galaxy-bias and TATT tables.

TATT intrinsic alignment and the one-loop galaxy bias need
perturbation-theory integrals, computed by FAST-PT. Two codes compute
them: CFASTPT, in C (IA_code: 0, the default of every likelihood), and
the Python FAST-PT theory block (IA_code: 1), which serves as an
independent check of the C code. Tests 16-18 score Python FAST-PT
against CFASTPT at 30 points (the comment block below gives the
details).

A failure prints the table of the points and the largest delta chi2:
the two codes no longer give the same likelihood. The runs at
FASTPT_HIGH_SETTINGS are reported only.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest ./projects/roman_real/tests/data_vector/test_fastpt.py
"""

import os
from pathlib import Path

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import sys

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
from shared_test_units.fastpt_kernels import fastpt_kernel_parity_suite


# Unit tests 16-18: cfastpt vs Python FAST-PT, compared directly.
#
# TATT needs perturbation-theory integrals from cfastpt (C, IA_code: 0, the
# default) or the Python FAST-PT theory block (IA_code: 1). Tests 16-18
# (example1, example2, example2_2x2pt) evaluate the 30 points of
# FASTPT_COMPARISON_POINTS with cfastpt, FASTPT at FASTPT_LOW_SETTINGS (pass
# rule: delta chi2 against cfastpt) and FASTPT at FASTPT_HIGH_SETTINGS
# (advisory), each in its own subprocess. --high=1 repeats them at the
# pushed settings; --mask selects the scale cuts (see conftest.py). The
# 3x2pt sweep does not run under --mask=ones: CosmoLike rejects that
# covariance as not positive definite. The design is shared with lsst_y1.
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_real/tests/data_vector/test_fastpt.py::TestCfastptVsFastptSweep [--mask=ones]

# The shared factories (cosmolike_core/shared_test_units/suites.py) build
# the classes; assigning each return value to the usual module-level
# name is what makes pytest collect it here, under the original test class names.
# Each case is (method name, test number, example, report label); the
# label stops before the IA model, which the factory appends.
TestCfastptVsFastptSweep = u.fastpt_sweep_suite(
    u,
    name="TestCfastptVsFastptSweep",
    cases=(
        (
            'test_x16_cfastpt_vs_fastpt_sweep',
            16,
            'example1',
            'example1 (cosmic shear',
        ),
        (
            'test_x17_cfastpt_vs_fastpt_sweep_3x2pt',
            17,
            'example2',
            'example2 (3x2pt',
        ),
        (
            'test_x18_cfastpt_vs_fastpt_sweep_2x2pt',
            18,
            'example2_2x2pt',
            'example2_2x2pt (2x2pt',
        ),
    ),
)


# The Halofit-vs-EuclidEmulator2 checks NL1-NL2 are in test_matter_power.py.

# Compare the unprojected spectra on identical linear-power inputs.
TestFastptKernelParity = fastpt_kernel_parity_suite(Path(__file__).resolve().parents[2].name)
