# Covariance tests

## Table of contents

1. [Overview of the tests](#the_tests)
2. [Running the tests](#running)
3. [How much does the covariance change the forecast?](#convergence)
4. [Which errors can the component tests catch?](#checks)
5. [Reading a run and resuming it](#records)

## Overview of the tests <a name="the_tests"></a>

The shared test units README of Cosmolike Core, section "Covariance
tests", explains what these tests share with the other projects: the
covariance terms G, SSC and cNG, the commands, the fixed-derivative
forecast, the matrix checks, the goodness-of-fit comparison and the
records of a run. This guide calls it the shared section, names its parts
by their titles, and gives the Roman real-space survey facts and results.

The [data-vector tests](../data_vector/README.md) measure errors in the
mean prediction. These tests measure how numerical errors in the 3×2pt
covariance change the constraints on cosmological parameters. The run
compares three numerical profiles of the covariance (MCMC, Midpoint and
Postprocessing) and two finer halo integrals added to Postprocessing,
with one set of derivatives and the same simulated noise. The results are
advisory: no threshold selects a setting, and the covariance used for
inference stays unchanged.

## Running the tests <a name="running"></a>

First compile the project with covariance support
([build instructions](../../README.md#computing_covariances)). Run the
commands of the shared test units README of Cosmolike Core, section
"Running the covariance tests", with `COCOA_PROJECT=roman_real`.

The runs write into the project's `projects/roman_real/chains/` folder; the
paths below start at `chains/`. On a cluster, follow the shared section's
FAQ "How do I run the covariance tests on a cluster?" with the same key.
This project's [UofA example](run_uofa.sbatch) asks for one node for
five hours: 18 MPI ranks with five threads each compute the derivatives,
and two ranks with 45 threads each build the matrices.

## How much does the covariance change the forecast? <a name="convergence"></a>

### Hold the data-vector derivatives fixed

The [accuracy driver](check_accuracy.py) computes the full 3×2pt
derivative matrix once, in 33 columns, at the **Highest** setting of the
[data-vector Fisher ladder](../check_fom_convergence.py), with both
non-Limber early exits off:

    accuracyboost: 3
    integration_accuracy: 2
    nonlimber_accuracyboost: 4
    non-Limber cap: 225
    CAMB AccuracyBoost: 3
    CAMB k_per_logint: 75

The [3×2pt benchmark](../fisher_reference/mcmc_w0wa/3x2pt/benchmark.yaml)
has a neutrino mass of 0.06 eV and varies both dark-energy coordinates
around ΛCDM. The [production covariance](../../covariance/README.md) uses
its own fiducial, with massless neutrinos and zero intrinsic alignment.
The shared section, "Holding the data-vector derivatives fixed", explains
why only the relative FoM changes below measure numerical accuracy.

### Which numerical settings change?

The [profile reader](accuracy_profiles.py) starts with the
[3×2pt MCMC configuration](../baseline_yamls/mcmc/EXAMPLE_MCMC4.yaml).
The [data-vector selection code](../data_vector/score_w0wa_table1_post.py)
joins the high CAMB setting of the [w0wa scan](../data_vector/w0wa_accuracy/3x2pt/results.json)
with the selected [CosmoLike postprocessing row](../data_vector/w0wa_accuracy/3x2pt/cosmolike_postprocessing.json).
The reader pins both source-record hashes and the combined setting hash.
The 3×2pt combined setting has no scored `table1_postprocessing.txt` receipt;
its covariance profile is an advisory numerical endpoint, not a measured
data-vector accuracy claim. Midpoint has no data-vector accuracy
measurement of its own.

<!-- results: profile_settings -->
**Table 1.** The three inputs share the production survey, noise and
[base integration settings](../../covariance/default.yaml). Only the
Gaussian radial rule changes among the quadrature rules. The two boosts
in the first and last parts of the table act on different codes.

| Setting | MCMC | Midpoint | Postprocessing |
| --- | ---: | ---: | ---: |
| Shared core table factor `core_accuracyboost` | 1 | 2 | 3 |
| Gaussian radial level `integration_accuracy_limber` | 1 | 2 | 3 |
| Gaussian nodes per radial panel | 128 | 256 | 512 |
| Halo level `integration_accuracy_halo`, inherited | 0 | 0 | 0 |
| Signal cutoff `ell_max` | 100,000 | 150,000 | 200,000 |
| Data-vector exclusive non-Limber cap | 225 | 513 | 800 |
| Covariance last corrected multipole `nonlimber_lmax` | 224 | 512 | 799 |
| Native `nonlimber_accuracyboost` | 1 | 1 | 1 |
| Effective FFTLog distance factor | 1 | 2 | 4 |
| FFTLog distance samples | 4,097 | 8,193 | 16,385 |
| CAMB `AccuracyBoost` | 1.05 | 1.525 | 2 |
| CAMB `k_per_logint` | 10 | 30 | 50 |
| CAMB input `kmax` in inverse Mpc | 10 | 30 | 50 |
| Likelihood `kmax_boltzmann` in inverse Mpc | 7.5 | 23.75 | 40 |
| Effective CAMB range in inverse Mpc | 10 | 47.5 | 120 |

**How to read Table 1.** Accuracy increases from left to right. The last
five rows set the CAMB calculation and the rows above them the CosmoLike
one; the shared section, "The three profiles and the halo refinements",
says what each control does. One Gaussian radial rule serves every galaxy
and shear pair; its 128-, 256- and 512-node rules form a covariance-only
refinement sequence, separate from the likelihood's probe integration
settings. At Midpoint, CAMB computes the power spectrum to
`max(30, 23.75 × 2) = 47.5` inverse Mpc: the larger of the input `kmax`
and `kmax_boltzmann` times the table boost.

### How much does the halo quadrature matter?

The three profiles of Table 1 all use 96 halo nodes. Two more covariances
repeat Postprocessing with only `integration_accuracy_halo` raised. The
shared section, "The three profiles and the halo refinements", lists what
this control refines and how to read each row of Table 4.

<!-- results: halo_settings -->
**Table 2.** The halo check reuses the Postprocessing matrix from Table 1
and adds two finer integration rules.

| Matrix | Halo level | Nodes per radial, mass and tree panel | Tree panels |
| --- | ---: | ---: | ---: |
| `postprocessing` | 0 | 96 | 20 |
| `halo_128` | 1 | 128 | 21 |
| `halo_256` | 2 | 256 | 22 |

### Check the covariance before solving

The real-space matrix has 2,115 rows. Its 15 angular bins repeat for
36 source pairs in each of ξ₊ and ξ₋, 61 measured lens–source pairs in γₜ
and eight lens bins in galaxy clustering. The [example mask](../../data/example1.mask)
retains 1,950 rows. Before any solve, the test checks these pair identities
and angular bins, the components and the positivity of the total, as the
shared section, "Checking the covariance before solving", lists. A
nonpositive mode in the total stops the test.

### Read the FoM comparison

Tables 3 and 4 give the signed changes of the three FoMs that the shared
section, "Reading the FoM comparison", defines: $`(w_0,w_a)`$, and
$`(10^9A_s,\Omega_m)`$ with dark energy free and in ΛCDM.

<!-- results: profile_fom_changes -->
**Table 3.** Signed changes of the three FoMs from the first profile of
each row to the second, and the change of a marginalized parameter
error, $`100(\sigma_B/\sigma_A-1)`$, that is largest in magnitude, with
its sign and parameter. The
variance ratios of each pair are in `convergence.json`.

| Change | FoM $`(w_0,w_a)`$ | FoM $`(10^9A_s,\Omega_m)`$, dark energy free | FoM $`(10^9A_s,\Omega_m)`$, ΛCDM | Largest error change (parameter) |
| --- | ---: | ---: | ---: | ---: |
| MCMC → Midpoint | +0.031% | +0.044% | +0.026% | −0.036% (`omegab`) |
| MCMC → Postprocessing | +0.035% | +0.050% | +0.032% | −0.045% (`omegab`) |
| Midpoint → Postprocessing | +3.8×10⁻³% | +5.9×10⁻³% | +5.6×10⁻³% | −8.6×10⁻³% (`omegab`) |

<!-- results: halo_fom_changes -->
**Table 4.** The same changes for the halo refinements of Table 2, at
fixed Postprocessing settings.

| Change | FoM $`(w_0,w_a)`$ | FoM $`(10^9A_s,\Omega_m)`$, dark energy free | FoM $`(10^9A_s,\Omega_m)`$, ΛCDM | Largest error change (parameter) |
| --- | ---: | ---: | ---: | ---: |
| Postprocessing → `halo_128` | −1.5×10⁻⁵% | −2.9×10⁻⁵% | −1.6×10⁻⁵% | +1.9×10⁻⁵% (`omegam`) |
| `halo_128` → `halo_256` | +8.6×10⁻⁶% | +1.8×10⁻⁵% | +1.8×10⁻⁵% | −1.2×10⁻⁵% (`omegam`) |
| Postprocessing → `halo_256` | −6.8×10⁻⁶% | −1.1×10⁻⁵% | +2.0×10⁻⁶% | +6.7×10⁻⁶% (`omegam`) |

**How to read Tables 3 and 4.** Each row compares two covariances with
the same derivatives, fiducials and survey, so a change comes from the
numerical settings alone. The MCMC to Postprocessing row is the error of
the MCMC covariance against the most refined profile; the Midpoint to
Postprocessing row shows whether refining further still moves the
forecast. In Table 4, the Postprocessing to `halo_256` row is the error
of the production halo rule and the `halo_128` to `halo_256` row shows
whether a further refinement still moves the forecast. A positive FoM
change means a smaller forecast ellipse with the second covariance; a
positive error change means a larger error.

### Would the same data pass a goodness-of-fit check?

Every covariance scores the same Gaussian mocks, drawn from
Postprocessing. The shared section, "The goodness-of-fit comparison",
defines the statistic and the probability to exceed (PTE).

<!-- results: goodness_of_fit -->
**Table 5.** Goodness of fit of each covariance on the same mocks drawn
from Postprocessing: the mean $`\chi^2`$, the shares of mocks with PTE
below 0.05 and 0.01, and the largest share of mocks whose verdict at each
threshold changes between two compared covariances.

| Matrix (10,000 mocks, 1,950 degrees of freedom) | Mean $`\chi^2`$ | Share with PTE < 0.05 | Share with PTE < 0.01 |
| --- | ---: | ---: | ---: |
| MCMC | 1,950 | 0.049 | 9.8×10⁻³ |
| Midpoint | 1,950 | 0.049 | 9.9×10⁻³ |
| Postprocessing | 1,950 | 0.049 | 9.9×10⁻³ |
| `halo_128` | 1,950 | 0.049 | 9.9×10⁻³ |
| `halo_256` | 1,950 | 0.049 | 9.9×10⁻³ |
| Largest share of mocks that change verdict between a compared pair (the rows of Tables 3 and 4) | – | 4.0×10⁻⁴ | 1.0×10⁻⁴ |

**How to read Table 5.** Under the generating covariance the mean
$`\chi^2`$ equals the degrees of freedom and each share equals its
threshold, within the noise of the mocks. A covariance that understates
the scatter raises the mean $`\chi^2`$ and the shares; one that
overstates it lowers them. The last row counts the mocks that pass with
one covariance and fail with another.

Table 6 replaces one component of Postprocessing at a time, to find
changes of G, SSC and cNG that cancel in the total.

<!-- results: component_swaps -->
**Table 6.** Signed FoM changes when one component of Postprocessing is
replaced by the same component of another matrix.

| Postprocessing with one component replaced | FoM $`(w_0,w_a)`$ | FoM $`(10^9A_s,\Omega_m)`$, dark energy free | FoM $`(10^9A_s,\Omega_m)`$, ΛCDM |
| --- | ---: | ---: | ---: |
| G from MCMC | −0.022% | −0.031% | −0.026% |
| SSC from MCMC | −0.013% | −0.020% | −6.3×10⁻³% |
| cNG from MCMC | +9.3×10⁻⁴% | +8.7×10⁻⁴% | +3.9×10⁻⁴% |
| G from Midpoint | −3.7×10⁻³% | −5.8×10⁻³% | −5.4×10⁻³% |
| SSC from Midpoint | −1.4×10⁻⁴% | −1.7×10⁻⁴% | −2.6×10⁻⁴% |
| cNG from Midpoint | +1.2×10⁻⁴% | +1.3×10⁻⁴% | +9.1×10⁻⁵% |
| SSC from `halo_128` | −1.2×10⁻⁵% | −2.6×10⁻⁵% | −1.5×10⁻⁵% |
| cNG from `halo_128` | −3.6×10⁻⁶% | −2.7×10⁻⁶% | −1.6×10⁻⁶% |
| SSC from `halo_256` | −5.7×10⁻⁶% | −1.0×10⁻⁵% | +2.3×10⁻⁶% |
| cNG from `halo_256` | −1.0×10⁻⁶% | −7.1×10⁻⁷% | −2.7×10⁻⁷% |

**How to read Table 6.** Compare each replacement with the change of the
whole matrix in Table 3 or 4. A component change much larger than the
whole-matrix change shows that the changes of the components cancel in
the total.

## Which errors can the component tests catch? <a name="checks"></a>

The component tests check single covariance terms on small test surveys.
The shared section, "Which errors can the component tests catch?", pairs
each test file of this folder with the error it catches. Here the
[mask test](test_fom_mask.py) checks the example mask, including the
excluded galaxy–shear pairs, against the covariance
row identities, and the [forecast test](test_forecast.py) runs the
project forecast check of the Cosmolike Core README with the Roman
covariance adapter.

## Reading a run and resuming it <a name="records"></a>

Each run keeps its records in `chains/covariance_tests/<run>`. The tables
of this guide come from one such run; a new run writes the same
quantities to `convergence.md` and `convergence.json` in its folder. Run
the commands of the shared test units README of Cosmolike Core, section
"Reading a run and resuming it", with `COCOA_PROJECT=roman_real`.
