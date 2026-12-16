"""Exercise the Roman numerical settings selected before a grid scan."""

import json
import os
from pathlib import Path
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[2]
TESTS = PROJECT / "tests"
COCOA = PROJECT.parents[1]

sys.path.insert(0, str(COCOA / "external_modules/code/cosmolike_core"))
from shared_test_units.worker_process import run_worker


def _settings():
    """Read the full Stage 2 inputs in a fresh interpreter, without a CAMB call."""
    sys.path.insert(0, str(TESTS))
    sys.path.insert(0, str(PROJECT / "interface"))
    sys.path.insert(0, str(COCOA / "cobaya"))
    import cocoa_test_utils as u
    import accuracy_grid_scan as grid
    import nonlimber_bias as bias
    from shared_test_units import native_integration as native
    from shared_test_units.freeze import _read_freeze_source

    record = {"radial": bias.study.radial_baseline(u)}
    for bank in ("focused", "broad"):
        inputs = grid.load_inputs(
            family="3x2pt_nla",
            bank=bank,
            effect="pk_k",
        )
        block = inputs["info"]["likelihood"][inputs["likelihood"]]
        record[bank] = {}
        for key in (
            "nonlimber_accuracyboost",
            "lmax_nonlimber",
            "nonlimber_tolerance_gg",
            "nonlimber_tolerance_gs",
            "pk_z_refinement",
            "pk_k_refinement",
            "integration_accuracy_gs",
            "internal_accuracyboost",
        ):
            record[bank][key] = block[key]

    case = u.EXAMPLES["example2_2x2pt"]
    source = _read_freeze_source(
        project_dir=str(PROJECT),
        source=case["provenance"],
    )
    camb = source["theory"]["camb"]["extra_args"]
    reduced, name, _ = native._native_trial_info(
        u=u,
        config={"example": "example2_2x2pt", "tatt": False},
        expected_camb=camb,
        setting=native._shipped_setting(u, "combo_2x2pt.yaml"),
    )
    native._native_mcmc_controls(
        u=u,
        family="2x2pt_nla",
        case=case,
        block=reduced["likelihood"][name],
        label="frozen trial",
    )
    record["reduced_radial"] = reduced["likelihood"][name]["nonlimber_accuracyboost"]

    # Explicit custom models retain their own inputs. A mismatch in a
    # control the scan never selects must still be caught.
    config = {"example": "example2", "tatt": False}
    setting = native._shipped_setting(u, "combo_3x2pt.yaml")
    custom, like, _ = native._native_trial_info(
        u=u,
        config=config,
        expected_camb=camb,
        setting=setting,
        inputs=(u.load_frozen_info(example="example2", tatt=False), {}),
    )
    record["custom_radial"] = custom["likelihood"][like]["nonlimber_accuracyboost"]
    block = dict(block)
    block["nonlimber_zmax"] = 99.0
    try:
        native._native_mcmc_controls(
            u=u,
            family="3x2pt_nla",
            case=u.EXAMPLES["example2"],
            block=block,
            label="frozen trial",
        )
    except AssertionError as error:
        assert "nonlimber_zmax" in str(error)
    else:
        raise AssertionError("an unrelated control mismatch passed")

    key = native._native_reference_key(
        store={"cocoa_root": str(COCOA), "sources_sha256": "stage2-test"},
        u=u,
        config=config,
        expected_camb=camb,
        family="3x2pt_nla",
        setting=setting,
        points=[(0, {"As_1e9": 2.1})],
    )
    record["reference_setting"] = key["setting_sha256"]
    record["reference_key"] = key["key_sha256"]
    return record


def _probe(working):
    """Read Stage 2 loaders with the YAML source set before import."""
    environment = os.environ.copy()
    environment["ROOTDIR"] = str(COCOA)
    environment.pop("COCOA_TEST_RUN", None)
    environment.pop("COCOA_TEST_YAMLS", None)
    if working is not None:
        environment["COCOA_TEST_YAMLS"] = str(working)
    result = run_worker(
        args=[sys.executable, str(Path(__file__).resolve())],
        cwd=COCOA,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert 0 == result.returncode, result.stdout + result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def _select(path, old, new):
    """Change one pinned setting in a disposable evaluation copy."""
    text = path.read_text()
    assert 1 == text.count(old)
    path.write_text(text.replace(old, new))


def test_stage2_replays_selected_radial_and_grid_controls(tmp_path):
    """A fresh run's 1-to-2 choice reaches both banks, reduced 2x2pt and its key."""
    ordinary = _probe(working=None)
    working = tmp_path / "yamls"
    shutil.copytree(TESTS / "baseline_yamls", working)
    for relative in ("EXAMPLE_EVALUATE2.yaml", "mcmc/EXAMPLE_MCMC2.yaml"):
        path = working / relative
        _select(path, "nonlimber_accuracyboost: 1.0", "nonlimber_accuracyboost: 2.0")
        _select(path, "lmax_nonlimber: 225", "lmax_nonlimber: 300")
        _select(path, "nonlimber_tolerance_gg: 0.001", "nonlimber_tolerance_gg: 0.0")
        _select(path, "nonlimber_tolerance_gs: 0.0002", "nonlimber_tolerance_gs: 0.0")
        _select(path, "pk_z_refinement: 1", "pk_z_refinement: 2")
        _select(path, "integration_accuracy_gs: 1.0", "integration_accuracy_gs: 2.0")
        _select(path, "internal_accuracyboost: 1.0", "internal_accuracyboost: 2.0")
    selected = _probe(working=working)

    assert 1 == ordinary["radial"] and 2 == selected["radial"]
    assert 1.0 == ordinary["reduced_radial"]
    assert 2.0 == selected["reduced_radial"]
    assert 1.0 == ordinary["custom_radial"] == selected["custom_radial"]
    for bank in ("focused", "broad"):
        assert ordinary[bank]["nonlimber_accuracyboost"] == 1.0
        assert ordinary[bank]["pk_z_refinement"] == 1
        assert selected[bank] == {
            "nonlimber_accuracyboost": 2.0,
            "lmax_nonlimber": 300,
            "nonlimber_tolerance_gg": 0.0,
            "nonlimber_tolerance_gs": 0.0,
            "pk_z_refinement": 2,
            "pk_k_refinement": 1,
            "integration_accuracy_gs": 2.0,
            "internal_accuracyboost": 2.0,
        }
    assert ordinary["reference_setting"] != selected["reference_setting"]
    assert ordinary["reference_key"] != selected["reference_key"]


if "__main__" == __name__:
    print(json.dumps(_settings()))
