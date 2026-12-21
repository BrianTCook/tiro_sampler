# The NGC 5466 models

Two models of an NGC 5466 progenitor, started 5 Gyr in the past on the orbit that ends at the cluster's
present position: a non-spinning control, and one spinning at 0.999 of the critical rate **against** its
orbit. `get_ngc5466_ics.sh` builds five realisations of each.

## The two models

Both are psi = 3 TIRO models with the same physical scale:

| | value | source |
|---|---|---|
| N | 200 000 equal-mass particles | chosen |
| M_GC | 5.89e4 Msun | 1.05 x the present-day 5.61e4 Msun (Baumgardt) |
| r_hm | 14.44 pc | 1.05 x the present-day 13.75 pc |
| host, r_gal | `mw2022_sph`, 19.0897 kpc | radius whose circular frequency equals the orbit-averaged <Omega_c^2>^1/2 = 9.43 km/s/kpc; gives nu = 1.833 |
| rho_0 | 7.518 Msun/pc^3 | makes the zeta = -1 model's r_hm equal 14.44 pc at this M_GC (epsilon = 2.191e-4) |

The mass and radius are set 5% above the present-day values to allow for the evolution over the run.

```sh
python generate_ics_for_spinning_clusters.py 200000 --psi 3 --host mw2022_sph --r_gal 19.0897 --M_GC 5.89e+04 --rho_0 7.518 --n_real 5 --zeta -1
python generate_ics_for_spinning_clusters.py 200000 --psi 3 --host mw2022_sph --r_gal 19.0897 --M_GC 5.89e+04 --rho_0 7.518 --n_real 5 --zeta_max --zeta_safety 0.999
```

1. **Non-spinning** (`--zeta -1`, omega = 0): the control. r_hm = 14.44 pc.
2. **Critical spin** (`--zeta_max`): zeta = 0.999 zeta_crit = 3.957 (zeta_crit = 3.961), i.e.
   omega = sqrt(1 + zeta) Omega = 2.23 Omega at the matched radius. r_hm = 14.54 pc.

The orbit is eccentric and inclined (r_peri 6.5 kpc, r_apo 54.6 kpc) and the N-body runs integrate it in
the full MilkyWayPotential2022, so `r_gal` is a proxy for a frequency and not a place the cluster sits.
`README.md` quantifies what that approximation costs.

## Where the orbit and the spin axis come from

The N-body run starts from the present-day phase-space position integrated back 5 Gyr in
MilkyWayPotential2022:

    (x, y, z)    = (-13.496704, -26.719630, -24.533655) kpc
    (vx, vy, vz) = (-9.110594, -81.111253, -148.408142) km/s

The sampler writes a model spinning about its own +z, with +x the tidal axis. "Retrograde" is a statement
about how that frame sits in the host, and the N-body code sets it when it loads the file: the file's +z
is placed on the spin axis and its +x on the host-to-cluster direction at the start (projected
perpendicular to the spin axis). The spin axis is the run-averaged direction of the orbital angular
momentum,

    <L_hat> = (+0.609172, -0.731662, +0.305908),

with +<L_hat> for the control and -<L_hat> for the spinning model. In ZYZ Euler angles
R = Rz(phi) Ry(theta) Rz(psi), in degrees:

| model | phi | theta | psi |
|---|---|---|---|
| control | -50.219694 | 72.187219 | -45.495850 |
| spinning, retrograde | 129.780306 | 107.812781 | 45.495850 |

The two frames differ by a half turn about the tidal axis. That is a proper rotation, and TIRO's model is
even in y and z with the spin entering only as omega^2 = (1 + zeta) Omega^2, so the rotated file is the
same TIRO equilibrium with the sense of rotation reversed.

Consequences for the sampler:

- Generate the **ordinary** `--zeta_max` model. Do not negate velocities or flip any axis in the file;
  the N-body code does the flip, and doing it twice gives a prograde run.
- zeta_crit is sign-blind: TIRO's closed-Jacobi-surface criterion sees omega^2 only. Real retrograde
  clusters are harder to strip than prograde ones, so "critical" here means the TIRO limit, the same
  |omega| a prograde model would carry, not a measured retrograde stability limit.
- The orbit's L_hat turns 16.8 deg over the run, so no fixed axis is antiparallel throughout; the
  run-averaged one stays within 8.9 deg at all times, against 16.8 deg at the end for the start-of-run
  axis.

## What to check after generating

Expected directories:

- `tiro_ics_N200000_psi3.0_zeta-1.0_hostmw2022_sph_nu1.833_mgc5.89e+04_rho08e+00_rgal19.0897/seed{42,142,242,342,442}/`
- `tiro_ics_N200000_psi3.0_zeta4.0_hostmw2022_sph_nu1.833_mgc5.89e+04_rho08e+00_rgal19.0897/seed{42,142,242,342,442}/`

In each `seed*/`:

- `particles.csv`: 200 000 rows, 16 columns, mass 5e-6 each (Henon units).
- `henon_units.csv`: `U_self` = -0.5 exactly, `K` near 0.25 but not equal to it, and the pc and km/s per
  file unit.
- `parameters.csv`: `zeta` = -1 and 3.9569; `zeta_crit` = 3.9608 in both; `nu` = 1.8327.
- `physical_units.csv`: `r_hm_pc` = 14.44 (control) and 14.54 (spinning); `m_gc_phys_msun` = 5.89e4;
  `epsilon` = 2.191e-4.
- Spinning model: the generator's printed mean L_z is positive (spin about +z) and <v_rot/sigma> is about
  0.22; control: both consistent with zero.

Loaded with the angles above, the spinning model's spin axis in the host frame is
(-0.609172, +0.731662, -0.305908), the negative of the control's.
