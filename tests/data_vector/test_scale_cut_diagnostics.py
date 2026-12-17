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

# RTOL: the scalar and array overloads run the same batch engines, so
# they agree to rounding.
KK = np.array([
    0.05,
    0.2,
    1.0,
])       # wavenumbers in (Mpc/h)^-1
ELL = np.array([
    3.0,
    10.0,
    100.0,
    1000.0,
])  # two multipoles on the low-l branch (l <= 20), which must stay finite
RTOL = 1e-10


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


def test_dlnC_ss_dlnk(shear_state):
    """dlnC_ss/dlnk: finite, and the scalar call matches the array entry.

    The array overload returns (EE, BB) cubes indexed [k, l, ni, nj].

    Arguments:
      shear_state = the compiled interface at the fiducial (fixture).
    """
    ci = shear_state
    (EE, BB) = ci.dlnC_ss_dlnk_tomo_limber(k=KK, l=ELL)
    EE, BB = np.asarray(EE), np.asarray(BB)
    assert np.isfinite(EE).all() and np.isfinite(BB).all()
    (ee, bb) = ci.dlnC_ss_dlnk_tomo_limber(
        k=float(KK[1]),
        l=float(ELL[2]),
        ni=0,
        nj=1,
    )
    assert np.isclose(
        ee,
        EE[1, 2, 0, 1],
        rtol=RTOL,
    )
    assert np.isclose(
        bb,
        BB[1, 2, 0, 1],
        rtol=RTOL,
    )


def test_rf_C_ss(shear_state):
    """rf_C_ss: finite, inside [0, 1] up to quadrature slack, growing
    with the cutoff, and scalar-equal to the array entry at l = 3.

    Arguments:
      shear_state = the compiled interface at the fiducial (fixture).
    """
    ci = shear_state
    (EE, tmp) = ci.rf_C_ss_tomo_limber(k=KK, l=ELL)
    EE = np.asarray(EE)
    assert np.isfinite(EE).all()
    # a normalized cumulative fraction, monotone in the cutoff
    assert (-1e-6 < EE).all() and (EE < 1.0 + 1e-2).all()
    filled = 1e-12 < np.abs(EE[-1])
    assert (EE[-1][filled] >= EE[0][filled] - 1e-6).all()
    (ee, bb) = ci.rf_C_ss_tomo_limber(
        k=float(KK[1]),
        l=float(ELL[0]),
        ni=0,
        nj=1,
    )  # l = 3: a point on the low-l branch (l <= 20)
    assert np.isclose(
        ee,
        EE[1, 0, 0, 1],
        rtol=RTOL,
    )


def test_dlnxi_dlnk(shear_state):
    """dlnxi_pm/dlnk: finite, and the scalar call matches the array row.

    Arguments:
      shear_state = the compiled interface at the fiducial (fixture).
    """
    ci = shear_state
    (XP, XM) = ci.dlnxi_dlnk_pm_tomo_limber(k=KK)
    XP, XM = np.asarray(XP), np.asarray(XM)
    assert np.isfinite(XP).all() and np.isfinite(XM).all()
    (xp, xm) = ci.dlnxi_dlnk_pm_tomo_limber(k=float(KK[1]))
    assert np.allclose(
        np.asarray(xp),
        XP[1],
        rtol=RTOL,
    )
    assert np.allclose(
        np.asarray(xm),
        XM[1],
        rtol=RTOL,
    )


def test_rf_xi(shear_state):
    """rf_xi: finite, inside [0, 1] up to slack, and scalar-equal to the
    array entry [k, theta bin, ni, nj].

    Arguments:
      shear_state = the compiled interface at the fiducial (fixture).
    """
    ci = shear_state
    (XP, XM) = ci.rf_xi_tomo_limber(k=KK[:2])
    XP, XM = np.asarray(XP), np.asarray(XM)
    assert np.isfinite(XP).all() and np.isfinite(XM).all()
    assert (-1e-6 < XP).all() and (XP < 1.0 + 1e-2).all()
    assert (-1e-6 < XM).all() and (XM < 1.0 + 1e-2).all()
    (xp, xm) = ci.rf_xi_tomo_limber(
        k=float(KK[0]),
        nt=5,
        ni=0,
        nj=1,
    )
    assert np.isclose(
        xp,
        XP[0, 5, 0, 1],
        rtol=RTOL,
    )
    assert np.isclose(
        xm,
        XM[0, 5, 0, 1],
        rtol=RTOL,
    )


# Started as a script: the --plot / --redraw figure command of the
# module docstring. pytest imports the module instead, so this block
# stays idle under pytest.
if "__main__" == __name__:
    from shared_test_units.figures import shear_response_main
    shear_response_main(u=u)
