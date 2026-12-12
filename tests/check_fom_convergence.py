"""Screen CAMB Fisher FoM sensitivity at one fixed stencil spacing.

The figure of merit (FoM) is 1/sqrt(det C), with C the marginalized (w0, wa)
block of the inverse Fisher matrix F = D^T C^-1 D + P. The check builds one
full F at the MCMC accuracy with five-point stencils (2.5% relative steps),
estimates each derivative's noise from fourth differences, and recomputes
the noisiest derivatives at three higher settings. The last two settings must
agree to within 1% on every FoM target. CAMB computes every prediction.

Usage (from activated Cocoa; --probe 3x2pt selects the 3x2pt benchmark):
    mpirun -n 2 --bind-to none python -m mpi4py \
      projects/roman_real/tests/check_fom_convergence.py --mpi

Outputs: fisher/fom_accuracy.tsv and each stage's measured and omitted
derivatives in the run folder. Method and targets: the FoM section of
tests/data_vector/README.md.
"""

from compare_emulator_camb import main

# CosmoLike multiplies the global and radial boosts, then rounds up to
# the next power of two. The four stages have 4, 8, 16 and 16 times the
# base number of radial intervals. The optional radial-only measurement
# uses the same eightfold grid as the first joint refinement.
JOINT_LADDER = [
    (
        {
            "accuracyboost": 2.0,
            "integration_accuracy": 1,
            "nonlimber_accuracyboost": 4,
        },
        {"AccuracyBoost": 2.0, "k_per_logint": 50},
    ),
    (
        {
            "accuracyboost": 3.0,
            "integration_accuracy": 2,
            "nonlimber_accuracyboost": 4,
        },
        {"AccuracyBoost": 3.0, "k_per_logint": 75},
    ),
    (
        {
            "accuracyboost": 4.0,
            "integration_accuracy": 3,
            "nonlimber_accuracyboost": 4,
        },
        {"AccuracyBoost": 4.0, "k_per_logint": 100},
    ),
]
LADDERS = {
    "joint": JOINT_LADDER,
    "radial_then_joint": [
        ({"nonlimber_accuracyboost": 8}, {}),
    ] + JOINT_LADDER,
}


if "__main__" == __name__:
    main(fisher=True, ladders=LADDERS)
