"""Resolve Roman real 3x2pt profiles and independent halo refinements.

The MCMC example supplies the fast endpoint. The postprocessing endpoint
combines the committed w0wa high CAMB choice with the committed CosmoLike
postprocessing selection. The combined setting has no scored Table 1
receipt, so the two source records and reconstructed setting are pinned.
All five covariances use one radial rule for galaxy and shear pairs.
"""

from hashlib import sha256
from pathlib import Path
import sys


# Hashes of the two 3x2pt selection records used by table1_setting. A changed
# record needs a fresh review of the covariance endpoint before a large run.
SOURCE_SHA256 = {
    "cosmolike_postprocessing.json": "b96098bd0e6f76c5de13dd7539e613b08169a55ad7a28002e9c96bc0cc47a88d",
    "results.json": "570e798df2890540bcd499b48075fbf87480c646de96da26015954950d5d14f2",
}
# Canonical hash of the combined setting returned by score_w0wa_table1_post.
POST_SHA256 = "16abc1980f655b826cb57db213c946c4154286844406673d938e0d18757a8c0d"


def _controls(
    native,  # resolved likelihood settings
    camb,  # resolved CAMB extra arguments
):
    """Read the controls shared with the covariance at one endpoint."""
    if (camb["halofit_version"] != "mead2020"
            or camb["nnu"] != 3.046
            or camb["standard_neutrino_neff"] != 3.046
            or camb["lens_potential_accuracy"] != 1):
        raise ValueError("Verify the 3x2pt CAMB model, neutrino and lensing settings")
    return {
        "accuracyboost": native["accuracyboost"],
        "lmax": native["lmax"],
        "lmax_nonlimber": native["lmax_nonlimber"],
        "nonlimber_accuracyboost": native["nonlimber_accuracyboost"],
        "kmax_boltzmann": native["kmax_boltzmann"],
        "AccuracyBoost": camb["AccuracyBoost"],
        "k_per_logint": camb["k_per_logint"],
        "kmax": camb["kmax"],
    }


def profiles():
    """Return three survey profiles and two halo refinements of Postprocessing.

    Read the MCMC baseline and both measured postprocessing selection records.
    Keep both the input and effective CAMB wavenumber range in the plan. The
    covariance runs to the requested cap without likelihood early exits.

    Returns:
      The five requested covariance calculations in reporting order.
    Raises:
      ValueError if a source record or reconstructed endpoint changes.
    """
    data_vector = Path(__file__).resolve().parents[1] / "data_vector"
    sys.path.insert(0, str(data_vector))
    import score_w0wa_table1_post as table

    probe = "3x2pt"
    record_folder = data_vector / "w0wa_accuracy" / probe
    for name, expected_sha in SOURCE_SHA256.items():
        path = record_folder / name
        actual_sha = sha256(path.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"Roman real 3x2pt record {path} has SHA-256 {actual_sha}; "
                f"expected {expected_sha}. Review the covariance endpoint."
            )
    info, like = table.accuracy.configuration(probe=probe)
    if ("roman_real.combo_3x2pt" != like
            or "example1.dataset" != info["likelihood"][like]["data_file"]):
        raise ValueError(
            f"Roman real covariance needs MCMC4 example1.dataset; got {like} "
            f"and {info['likelihood'][like]['data_file']}. Review the baseline YAML."
        )
    ladder, _ = table.accuracy.candidates(
        info=info,
        like=like,
        probe=probe,
    )
    post, label = table.table1_setting(
        probe=probe,
        ladder=ladder,
        output_root=data_vector / "w0wa_accuracy",
    )
    actual_post_sha = table.accuracy.canonical(post)
    if ("all three + non-Limber 800 + (6,1,1,1)" != label
            or POST_SHA256 != actual_post_sha):
        raise ValueError(
            f"Roman real postprocessing label {label} has SHA-256 "
            f"{actual_post_sha}; expected {POST_SHA256}. Review both selection records."
        )
    start = _controls(
        native=info["likelihood"][like],
        camb=info["theory"]["camb"]["extra_args"],
    )
    end = _controls(native=post["likelihood"], camb=post["camb"])
    # A changed endpoint needs its numerical ranges and the common
    # Gaussian quadrature reviewed together before the derivative run.
    expected = {
        "accuracyboost": (1, 3),
        "lmax": (100000, 200000),
        "lmax_nonlimber": (225, 800),
        "nonlimber_accuracyboost": (1, 1),
        "kmax_boltzmann": (7.5, 40),
        "AccuracyBoost": (1.05, 2),
        "k_per_logint": (10, 50),
        "kmax": (10, 50),
    }
    middle = {}
    for key, pair in expected.items():
        values = start[key], end[key]
        if values != pair:
            raise ValueError(f"3x2pt {key} endpoints {values} differ from {pair}")
        middle[key] = (start[key] + end[key]) / 2
    # Round the half-integer multipole upward, then convert the
    # exclusive data-vector limit to the inclusive covariance cutoff.
    middle["lmax_nonlimber"] = (start["lmax_nonlimber"] + end["lmax_nonlimber"] + 1) // 2

    result = {
        "mcmc": start,
        "midpoint": middle,
        "postprocessing": end,
    }
    for level, row in enumerate(result.values(), start=1):
        row["integration_accuracy_limber"] = level
        row["lmax"] = int(row["lmax"])
        row["k_per_logint"] = int(row["k_per_logint"])
        requested = row["kmax_boltzmann"] * row["accuracyboost"]
        row["effective_kmax"] = max(row["kmax"], requested)
        # set_nl_nchi rounds the combined data-vector factor up to a
        # power of two. Retain the covariance's own starting mesh.
        factor = row["accuracyboost"] * row["nonlimber_accuracyboost"]
        radial = 1
        while radial < factor:
            radial *= 2
        row["radial_boost"] = radial
    # Reuse the original Postprocessing matrix as the 96-node halo baseline.
    result["halo_128"] = dict(end, integration_accuracy_halo=1)
    result["halo_256"] = dict(end, integration_accuracy_halo=2)
    return result
