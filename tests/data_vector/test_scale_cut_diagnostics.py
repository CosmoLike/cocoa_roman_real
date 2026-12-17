"""Unit test: the scale-cut diagnostic functions (cosmo2D_scuts).

The notebook diagnostics of arXiv:2011.06469: dlnC_ss/dlnk,
dlnxi_pm/dlnk and the response functions rf_C_ss and rf_xi, computed by
the batch engines of cosmo2D_scuts.c. A response function is the
fraction of a shear spectrum (or correlation function) that comes from
wavenumbers below a cutoff k. Each function has two overloads: a scalar
one (one k, one l or angular bin, one bin pair) and an array one (all
at once). The low multipoles of ELL (l <= 20) keep the low-l branch of
rf_C_ss under test, where a k underflow would call exit(1). On the
frozen TATT cosmic-shear fiducial: every overload is finite, scalar and
array overloads agree, and the response functions lie in [0, 1] and
grow with the cutoff.

Why: the notebooks choose scale cuts from these functions. A failure
names the function whose overloads disagree, or whose values are not
finite or leave [0, 1].

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s -v \\
        ./projects/roman_real/tests/data_vector/test_scale_cut_diagnostics.py

Started as a script, the file draws the response figure instead:
--plot FIGURE.png evaluates the model and saves the figure with its
arrays in FIGURE.npz (--samples N log-spaced wavenumbers, 497 by
default); --redraw FIGURE.png draws it again from FIGURE.npz, without a
model.
"""
import os
from pathlib import Path
import sys

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load; setdefault
# keeps a value the user exported and sets 4 otherwise.
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pytest

# tests/conftest.py puts tests/ on the module search path, so the harness
# imports directly when pytest collects this file.
if "__main__" == __name__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as u

from shared_test_units.scale_cut_suite import (
    build_rf_xi_test,
    test_dlnC_ss_dlnk,
    test_dlnxi_dlnk,
    test_rf_C_ss,
)

@pytest.fixture(scope="module")
def shear_state():
    """Evaluate the frozen TATT cosmic-shear fiducial once; return ci.

    A pytest fixture with scope="module" runs once for this file, and
    pytest hands its return value to every test that names shear_state
    as an argument. The evaluation leaves cosmolike holding the
    fiducial state that the diagnostics read.

    Returns:
      the compiled module cosmolike_roman_real_interface
    """
    info = u.load_frozen_info("example1", tatt=True)
    model = u.make_model(info)
    point = u.build_point(
        model,
        "example1",
        tatt=True,
    )
    u.evaluate_chi2(model, point)
    import cosmolike_roman_real_interface as ci
    return ci


test_rf_xi = build_rf_xi_test(check_xm_bounds=True)


# Started as a script: the --plot / --redraw figure command of the
# module docstring. pytest imports the module instead, so this block
# stays idle under pytest.
if "__main__" == __name__:
    from shared_test_units.figures import shear_response_main
    shear_response_main(u=u)
