"""Check the matter-power models, baryonic feedback and their numerical accuracy.

The classes and the function of this file, each documented next to it:

  - TestBaryonAccuracyAdvisory (BF0-BF7): default against high accuracy
    for each baryonic-feedback method, advisory;
  - TestBaryonDrift and test_emul2_applies_external_baryon_suppression:
    each feedback method against its frozen data vector, and the way the
    likelihood applies a suppression table supplied by a theory block;
  - TestEE2Race (test 19): the repeatability of the Cocoa version of
    EuclidEmulator2 (EE2) when other cosmologies run before;
  - TestHalofitVsEE2 (NL1, NL2): CAMB's HMCode2020 prescriptions
    against the EE2 gravity-only reference.

Why: the nonlinear matter power enters every prediction, so a change of
a model, or of its numerical accuracy, must show up as a delta chi2. A
failing check names the method or the cosmology and its delta chi2.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/roman_real/tests/data_vector/test_matter_power.py

Started as a script, the file runs one of three modes instead:

    --ee2-benchmark NEW_FOLDER [--dry-run] [--install]
        compare the installed EE2 with the original code on the survey's
        own inputs and time the boost call alone
        (shared_test_units/ee2_benchmark.py); --dry-run checks the inputs
        without building EE2, --install publishes the records;
    --redraw-ee2 RESULT_FOLDER
        redraw the EE2 figures from a saved benchmark;
    --redraw TABLE_FOLDER
        redraw the NL1/NL2 comparison from its saved tables, no model.
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import sys
from pathlib import Path
import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u

# Baryonic feedback accuracy checks BF0-BF7: default vs high accuracy.
#
# Built by baryon_accuracy_suite (cosmolike_core/shared_test_units/suites.py;
# the physics is in the cosmolike_core README, baryonic-feedback section).
# Each check evaluates example1 (cosmic shear, NLA) with one bfmt feedback
# method and reports an advisory delta chi2 between default and high
# accuracy; BF0 scans the accuracy knobs one at a time. Methods and points:
# cocoa_test_utils.BARYON_METHODS and BARYON_POINT_OVERRIDES. Expect minutes
# per check.
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_real/tests/data_vector/test_matter_power.py::TestBaryonAccuracyAdvisory

# The factory builds the test class bound to this project's tables;
# assigning it to the usual module-level name is what makes pytest
# collect it here, under the original test class names.
TestBaryonAccuracyAdvisory = u.baryon_accuracy_suite(u)


# Baryonic feedback drift tests and the EMUL2 provider check.
#
# Built by baryon_drift_suite (cosmolike_core/shared_test_units/suites.py).
# Each test evaluates example1 with one bfmt feedback method against that
# method's frozen data vector (generate_frozen_reference.py --baryons) and
# asserts chi2 <= chi2_tolerance. The EMUL2 check injects a theory block to
# test how the likelihood applies the factors and handles an invalid result.
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_real/tests/data_vector/test_matter_power.py -k "TestBaryonDrift or test_emul2_applies_external_baryon_suppression"

# The factory builds the test class bound to this project's tables;
# assigning it to the usual module-level name is what makes pytest
# collect it here, under the original test class names.
TestBaryonDrift = u.baryon_drift_suite(u)


def test_emul2_applies_external_baryon_suppression():
    """Check the Roman real space shear likelihood with known nonlinear power ratios.

    The test provider supplies unity or a ratio that varies across the
    requested grid. At fixed cosmology the factor at a chosen node must
    scale nonlinear power and leave linear power unchanged. A zero factor
    must raise before CosmoLike's tables are updated.
    """
    import numpy as np
    import pytest
    from cobaya.theory import Theory
    from cobaya.yaml import yaml_load_file
    import cosmolike_roman_real_interface as ci

    class FixedSuppression(Theory):
        """Supply known power ratios on the grid requested by the likelihood.

        A minimal Cobaya theory block. Cobaya calls must_provide with what
        the likelihood requests (here the z and k nodes of the table),
        get_can_provide to learn what the block supplies, and calculate at
        every new point. params declares the block's one input parameter,
        feedback_factor, which Cobaya passes to calculate.
        """

        params = {"feedback_factor": None}

        def must_provide(self, **requirements):
            """Store the redshifts and wavenumbers passed by Cobaya."""
            super().must_provide(**requirements)
            self.grid = requirements["baryon_suppression"]

        def get_can_provide(self):
            """Advertise the product the likelihood reads."""
            return ["baryon_suppression"]

        def calculate(
            self,
            state,  # Cobaya state receiving the baryon-suppression table
            want_derived=True,  # Cobaya derived-output request, unused here
            **params_values_dict,  # sampled feedback_factor used to construct the table
        ):
            """Write the sampled factor's table into the Cobaya state.

            Arguments:
              state              = Cobaya's dictionary of results for this
                                   point; the table goes into
                                   state["baryon_suppression"].
              want_derived       = Cobaya's request for derived parameters;
                                   this block has none.
              params_values_dict = the input parameters, collected by
                                   ** into a dictionary; feedback_factor
                                   sets the table.

            Side effects:
              state["baryon_suppression"] = {z node: ratio at the k nodes}.
            """
            factor = params_values_dict["feedback_factor"]
            rows = {}
            k = self.grid["k"]
            # factor 1 gives exactly one (no feedback); any other factor a
            # ratio that varies with z and k, so a table read at the wrong
            # node gives a wrong expected value below
            for z in self.grid["z"]:
                if 1.0 == factor:
                    rows[z] = np.ones_like(k)
                else:
                    rows[z] = factor * (1.0 + 0.005 * z + 0.02 * np.log10(k))
            state["baryon_suppression"] = rows

    project = Path(__file__).resolve().parents[2]
    # the baseline copy (or the --yamls file), never the user's example
    info = yaml_load_file(str(project / u.test_yaml("EXAMPLE_EMUL2_EVALUATE1.yaml")))
    point = info.pop("sampler")["evaluate"]["override"]
    info.pop("output")
    # the zero factor must reach pytest as a ValueError: Cobaya turns an
    # error into a rejected point when stop_at_error is False, as this
    # example ships it
    info["stop_at_error"] = True
    info["likelihood"]["roman_real.cosmic_shear"]["external_baryon_suppression"] = True
    # "external" lets Cobaya take the class itself instead of a module name
    info["theory"]["fixed_suppression"] = {"external": FixedSuppression}
    info["params"]["feedback_factor"] = {"prior": {"min": -0.5, "max": 1.5}}
    point["feedback_factor"] = 1.0

    with u.make_model(info) as model:
        assert "camb" not in model.theory
        likelihood = model.likelihood["roman_real.cosmic_shear"]
        grid = likelihood.get_requirements()["baryon_suppression"]
        # Any interior node serves. With the default grids of this yaml
        # (accuracyboost 1, refinements 1) the node is z = 25/35 ~ 0.71 and
        # log10(k Mpc) ~ -0.39, k ~ 0.41/Mpc: a mildly nonlinear scale
        # inside the range cosmic shear probes.
        redshift = grid["z"][25]
        k_index = 987
        # Convert the requested node to CosmoLike's (c/H0)^-1 units.
        k = grid["k"][k_index] * 299792.458 / point["H0"]
        a = 1.0 / (1.0 + redshift)
        unity = model.logposterior(point, cached=False)
        assert np.isfinite(unity.logpost)
        linear = ci.p_lin(k=k, a=a)
        nonlinear = ci.Pdelta(k=k, a=a)

        point["feedback_factor"] = 0.8
        suppressed = model.logposterior(point, cached=False)
        assert np.isfinite(suppressed.logpost)
        assert ci.p_lin(k=k, a=a) == linear
        rows = model.provider.get_result("baryon_suppression")
        expected = rows[redshift][k_index] * nonlinear
        scaled_power = ci.Pdelta(k=k, a=a)
        np.testing.assert_allclose(scaled_power, expected)
        assert scaled_power != nonlinear
        assert not np.array_equal(suppressed.loglikes, unity.loglikes)

        point["feedback_factor"] = 0.0
        with pytest.raises(ValueError, match="Invalid baryon suppression"):
            model.logposterior(point, cached=False)
        assert ci.Pdelta(k=k, a=a) == scaled_power

        point["feedback_factor"] = 1.0
        restored = model.logposterior(point, cached=False)
        np.testing.assert_array_equal(restored.loglikes, unity.loglikes)
        assert ci.Pdelta(k=k, a=a) == nonlinear


# Unit test 19: the OpenMP race check with EuclidEmulator2 on.
#
# The fiducial fresh and as the 10th of 10 cosmologies, with the nonlinear
# P(k) from the Cocoa build of EE2 (non_linear_emul: 1), must agree within
# RACE_TOLERANCE. The comparison with the original EE2 code is test 18 of
# lsst_y1; the numbers are shared.
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_real/tests/data_vector/test_matter_power.py::TestEE2Race

# The shared factories (cosmolike_core/shared_test_units/suites.py) build
# the classes; assigning each return value to the usual module-level
# name is what makes pytest collect it here, under the original test class names.
TestEE2Race = u.ee2_suite(
    u,
    name="TestEE2Race",
    race=(
        'test_x19_ee2_race_ten_in_a_row',
        19,
        'example1',
        'example1 (cosmic shear, NLA+EE2)',
    ),
)


# NL1. example1 (cosmic shear) and NL2. example2 (3x2pt): Halofit against
# the emulator under each masked inverse covariance. No pass/fail: the
# numbers show how much of the error budget the difference uses under the
# scale cuts (--mask, see conftest.py). NL2 does not run under --mask=ones:
# CosmoLike rejects that covariance as not positive definite.
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_real/tests/data_vector/test_matter_power.py::TestHalofitVsEE2 [--mask=ones]

# The shared factories (cosmolike_core/shared_test_units/suites.py) build
# the classes; assigning each return value to the usual module-level
# name is what makes pytest collect it here, under the original test class names.
TestHalofitVsEE2 = u.nonlinear_suite(
    u,
    name="TestHalofitVsEE2",
    cases=(
        (
            'test_nl1_halofit_vs_ee2_cosmic_shear',
            'NL1',
            'example1',
            'example1 (cosmic shear',
        ),
        (
            'test_nl2_halofit_vs_ee2_3x2pt',
            'NL2',
            'example2',
            'example2 (3x2pt',
        ),
    ),
)


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    if "--ee2-benchmark" in sys.argv[1:] or "--redraw-ee2" in sys.argv[1:]:
        from shared_test_units.ee2_benchmark import main

        main(u, sys.argv[1:])
    elif "--redraw" in sys.argv[1:]:
        import argparse
        from shared_test_units.figures import redraw_nonlinear_comparison

        parser = argparse.ArgumentParser(description="Redraw the nonlinear comparison.")
        parser.add_argument(
            "--redraw",
            type=Path,
            required=True,
            metavar="TABLE_DIRECTORY",
        )
        print(redraw_nonlinear_comparison(directory=parser.parse_args().redraw))
    else:
        unittest.main(verbosity=2)
