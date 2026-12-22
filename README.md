# tiro_sampler

Sampling and parameter-space exploration built on
[TIRO](https://github.com/lucyarditi/TIRO) (Arditi & Varri 2025), the
triaxial-rotating tidally-perturbed King model. TIRO itself is vendored
unmodified as a git submodule; everything here sits on top of it.

This repository generates the N-body initial conditions of the spinning
globular cluster models: rotating, tidally perturbed King models sampled as
equal-mass particles, with their physical scales and escape diagnostics. It is
meant to let a reader see exactly how those initial conditions were built and
to rebuild them.

## Reproducing the initial conditions

```sh
git clone --recurse-submodules <this repo>
cd tiro_sampler
pip install -r requirements.txt

bash get_cluster_ics.sh      # 8 models x 5 realisations, about 25 minutes on a 10-core laptop
bash get_ngc5466_ics.sh      # 2 models x 5 realisations, about 8 minutes
```

Both scripts write into `dec14_tiro_ics_subdir/` next to them (set `OUT_DIR` to
put the set elsewhere), one directory per model with one `seed*/` directory per
realisation, and refuse to overwrite an existing model. The realisations are
deterministic: the same seed gives the same `particles.csv` byte for byte on a
given machine and library stack.

| Model | `M_GC` [Msun] | `rho_0` [Msun/pc^3] | `r_gal` [kpc] | `zeta` | `r_hm` [pc] |
| --- | --- | --- | --- | --- | --- |
| compact, control | 2e5 | 500 | 3 | -1 | 5.36 |
| compact, spinning | 2e5 | 500 | 3 | 15.63 | 5.40 |
| compact, control | 2e5 | 500 | 10 | -1 | 5.36 |
| compact, spinning | 2e5 | 500 | 10 | 126.53 | 5.41 |
| puffy, control | 5e4 | 80 | 3 | -1 | 6.21 |
| puffy, spinning | 5e4 | 80 | 3 | 0.908 | 6.25 |
| puffy, control | 5e4 | 80 | 10 | -1 | 6.22 |
| puffy, spinning | 5e4 | 80 | 10 | 18.72 | 6.27 |
| NGC 5466, control | 5.89e4 | 7.518 | 19.09 | -1 | 14.44 |
| NGC 5466, spinning | 5.89e4 | 7.518 | 19.09 | 3.957 | 14.54 |

Every model has King concentration `psi = 3`, N = 200000 equal-mass particles,
the `mw2022_sph` host and seeds 42, 142, 242, 342, 442. `zeta = omega^2/Omega^2 - 1`
is the degree of asynchronism: -1 is non-rotating, 0 is synchronous with the
orbit. The spinning models are built at 0.999 `zeta_crit`, where `zeta_crit` is
the spin at which the model's zero-velocity surface opens at L1
(`critical_spin.py`); the fraction is a safety margin (`ZETA_SAFETY` in the
scripts) and exactly 1 is refused.

`python collate_ics_table.py` then prints the LaTeX summary table of the set,
and `python sollima_rotation_amplitude.py` writes the rotation-amplitude tables
`sollima_amplitude_by_seed.csv` and `sollima_amplitude_by_config.csv`. A single
model is built with the generator directly, for example

```sh
python generate_ics_for_spinning_clusters.py 200000 --psi 3 --host mw2022_sph \
    --M_GC 2e5 --rho_0 500 --r_gal 10 --zeta_max --zeta_safety 0.999 --n_real 5
```

## Layout

| File | What it does |
| --- | --- |
| `generate_ics_for_spinning_clusters.py` | Samples phase-space initial conditions for rotating, tidally perturbed King models and writes them in Henon units with measured rotation kinematics. |
| `critical_spin.py` | Critical spin `zeta_crit` of a TIRO model from the Jacobi integral: the fastest rotation whose zero-velocity surface is still closed at L1. |
| `explore_critical_spin.py` | Sweeps `(r_gal, psi, rho_0)` to map how much rotation support a critically spinning model can carry. |
| `host_potential.py` | Host galactic potentials (gala-backed), supplying `Omega^2(R)` and the tidal anisotropy `nu(R) = 3 - dlnM/dlnR` that TIRO needs. |
| `jacobi_escape.py` | Restricted-three-body escape machinery for an extended spherical host: `Phi_eff`, the collinear Lagrange points, the generalised Jacobi radius `r_J^3 = R^3 m / (nu M(<R))`, and `E_Jacobi`. Run it (`python -m jacobi_escape`) to print the host's Lagrange-point structure. |
| `collate_ics_table.py` | Collates generated IC runs into a LaTeX summary table. |
| `plot_rotation_diagnostic.py` | Regenerates `rotation_diagnostic.png` from an existing `particles.csv`. |
| `sollima_rotation_amplitude.py` | Measures the Sollima et al. (2019) rotation amplitude `A` from the particles of each IC realisation (joint fit of axis position angle, inclination and `A` to the three projected velocity components) and reports `A/sigma_0` and `A/sigma_1D`, the form in which MW GC rotation is tabulated, plus the rotational kinetic-energy fraction `xi` from their Appendix B. |
| `get_cluster_ics.sh` | Builds the eight cluster models of the paper, five realisations each. |
| `get_ngc5466_ics.sh` | Builds the NGC 5466 pair, a non-spinning control and a maximally spinning model, five realisations each. `NGC5466_N2E5_ICS.md` explains how its parameters were chosen. |
| `MW2022_DISK_IN_TIRO.md` | What it would take to build TIRO models in the full MilkyWayPotential2022, disk included, and why that is not done for the NGC 5466 runs. |
| `sollima_amplitude_by_seed.csv`, `sollima_amplitude_by_config.csv` | Output of `sollima_rotation_amplitude.py` for the set above. |
| `spinning_gcs_with_streams.csv` | Observed Milky Way globular clusters with measured rotation (`A_Rot`, `sig0`, `A_over_sigma`), for comparison with the models. |
| `tiro_critical_spin_hostmw2022_sph.csv` | Output of `explore_critical_spin.py` for the `mw2022_sph` host. |
| `tiro_path.py` | Puts the TIRO submodule on `sys.path` (TIRO is loose modules, not an installable package). |

## Host potentials and what TIRO can take from them

TIRO is a King model in equilibrium under the quadratic perturbation

    a_pert = (9 eps / 2) [ -zeta (x^2 + y^2) + z^2 - nu x^2 ],

which is the co-rotating tidal tensor of a **circular orbit in a spherical
host** written as a quadratic form. Everything the host contributes is two
scalars at the orbital radius `R`: the circular frequency `Omega^2 = Phi'(R)/R`,
which sets `eps`, and the anisotropy `nu = 1 - Phi''(R)/Omega^2`. The code
assumes that diagonal form throughout (the harmonic expansion in `TIRO.py`,
the L1 search along `+x`, the octant integrals in the sampler), so
`host_potential.py` offers only spherical hosts: a Kepler point mass and
`mw2022_sph`, the NFW halo plus Hernquist bulge and nucleus of gala's
`MilkyWayPotential2022` with its MN3 disk dropped. Inside the disk that is a
real omission; the models built here are the spherical approximation to the
Milky Way, not the Milky Way. `MW2022_DISK_IN_TIRO.md` sets out the two
levels of generalisation that would lift the restriction (an axisymmetric
host on a midplane orbit needs one extra parameter; an inclined or eccentric
orbit needs the full six-component tensor and full-sphere integrals) and
argues that neither is warranted for the runs below.

### The NGC 5466 runs are not equilibria of the potential they orbit in

The N-body runs that start from the `get_ngc5466_ics.sh` models integrate in the **full**
MilkyWayPotential2022 on NGC 5466's own eccentric, inclined orbit
(`r_peri` 6.5 kpc, `r_apo` 54.6 kpc). Their initial conditions are TIRO
equilibria of the spherical host at a fiducial radius `r_gal` chosen so that
the spherical host's circular frequency equals the orbit-averaged
`<Omega_c^2>^(1/2)` over the radial period containing the t = -5 Gyr start.
`r_gal` (19.09 kpc for the catalogue orbit) is
therefore a proxy for a frequency, not a place the cluster ever sits. The
approximation breaks in three places, in decreasing order of size:

1. **Eccentricity.** At the start the cluster is near apocentre, where the
   local `Omega_c` is only 0.36 of the orbit-averaged value used to build
   the model, and the azimuthal term of the tidal tensor is -0.87
   (in units of `Omega_c^2`) rather than TIRO's 0. The radial term grows by a
   factor of order `(r_apo/r_peri)^3` by pericentre, where the Pfeffer tidal
   radius (44 pc) falls inside the model's truncation radius (54 pc).
   No choice of host removes this; the model is out of equilibrium through
   every pericentre.
2. **`nu` mismatch.** The generator accepts only a host and `r_gal`, so it
   cannot match `Omega` and `nu` independently. Matching `Omega` leaves `nu`
   at 1.83 against the orbit-effective `<nu Omega_c^2>/<Omega_c^2>`
   of 2.06, 11% low. That shifts `r_J` by about 4% and
   `zeta_crit` by more. This is the only part of the mismatch that is a
   limitation of the sampler rather than of the physics.
3. **Disk and inclination.** At the start (38.7 kpc) the disk changes the
   radial tidal term by 9% and the vertical term by under 1%, with
   off-diagonal couplings of 1.5%; it carries a median 17% of the tensor norm
   along the orbit and up to 80% at pericentre. The disk also torques the
   orbit, turning the angular-momentum axis by 17 degrees over 5 Gyr, so no
   fixed spin frame is an equilibrium frame.

Evaluating the full potential at `r_gal` itself would not help: in the
midplane at 19 kpc the disk gives a vertical coefficient of 3.3 instead of
1, which describes a location the cluster never occupies. The practice is
therefore: spherical host at the `Omega`-matched radius for the initial
conditions, full MilkyWayPotential2022 in the N-body integration, and the
numbers above stated as the approximation.

## Units of the generated files

`particles.csv` is the physical TIRO model under one change of units: `G = 1`,
total mass 1, and a length unit chosen per realisation so that its
self-gravitational energy is `U_self = -1/2` (virial radius 1). The velocity
unit follows from that as `sqrt(G M_GC / L)`; it is not set separately, so the
kinetic energy is the model's own (`K/|U_self|` of 0.500 to 0.502, not exactly
1/2). Each `seed*/` directory holds, next to `particles.csv`:

| File | Contents |
| --- | --- |
| `parameters.csv` | The inputs of the model, plus the seed. |
| `physical_units.csv` | Physical scales of the model (`r_king_pc`, `r_hm_pc`, `m_gc_phys_msun`, `vel_scale_inv_kms`, ...). Identical across the seeds of a model. |
| `henon_units.csv` | The change of units of this realisation: `pc_per_length_unit`, `kms_per_velocity_unit`, `msun_per_mass_unit`, `myr_per_time_unit`, the `G` they were built with (astropy's), and the realised `K`, `U_self`, `U_ext` (split into its tidal and asynchronous-spin parts) in the file's units. |
| `particle_energies.csv` | Per-particle Jacobi energies in (km/s)^2, computed from the physical model. |
| `rotation_diagnostic.png` | Histogram of the per-particle rotation-over-dispersion measure. |

A model directory additionally holds `sampling_warnings.csv` if, for any of its
realisations, the density exceeded the rejection-sampling envelope; the file
lists the seeds and by how much. None of the models above produces one.

Positions times `pc_per_length_unit` and velocities times
`kms_per_velocity_unit` give the physical model in pc and km/s. A code with its
own value of `G` should either use the recorded velocity unit as it is or
rebuild it from the length unit and the mass.

The velocities are deliberately not rescaled to `K = 1/4`. That would be a
second, independent factor, which is no longer a change of units: it would
alter the ratio of the model's velocity scale to its length scale, and by an
amount that depends on the spin. The external (tidal and centrifugal) energy is
likewise left out of the normalisation and reported in `henon_units.csv`.

## The TIRO submodule

If you cloned without `--recurse-submodules`:

```sh
git submodule update --init --recursive
```

Scripts that need TIRO do `import tiro_path` before `from TIRO import Model`;
no `PYTHONPATH` fiddling is required as long as the submodule is populated.

The submodule is pinned on purpose to TIRO commit `25eb23a` (9 February 2026),
the version that generated the initial conditions, so a fresh clone reproduces
them. Later TIRO commits (through 5 November 2026) tighten the Poisson-solver
tolerances and store the solution as a Chebyshev series. For the ten models
here that changes `zeta_crit` by at most 1.7e-4 (relative), the dimensionless
mass by at most 2e-6 and the cluster boundary on the tidal axis by at most
0.15%, and the spinning models stay below the critical spin (0.9989 to 0.9992
of the newer `zeta_crit`).

Those commits also rename two `Model` methods that this repository calls:
`global_solution` became `global_potential` and `external_gradient` became
`external_dr`. Moving the pin therefore needs those calls updated in
`generate_ics_for_spinning_clusters.py`, `critical_spin.py` and
`explore_critical_spin.py` first:

```sh
git -C TIRO fetch origin && git -C TIRO checkout origin/main
git add TIRO && git commit -m "Bump TIRO submodule"
```

## Use of AI tools

Anthropic's Claude models (Claude Code) were used to write and validate parts
of this codebase, including portions of the code, the docstrings and the
design notes. Every line was reviewed by the author, who takes full
responsibility for the contents of this repository and for any errors in it.
