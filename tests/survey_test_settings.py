"""Roman real inputs for the shared survey test drivers."""

SETTINGS = {
    "covariance": {
        "adapter": "roman_real_covariance",
        "source": "EXAMPLE_EVALUATE_COVARIANCE.yaml",
        "joint": False,
        "matched_derivatives": True,
        "cluster_precision": False,
        "highest": (3, 2, 4, 3, 75),
    },
    "redshift_physical_covariance": True,
}
