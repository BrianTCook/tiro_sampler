#!/usr/bin/env python3
"""TIRO (Arditi & Varri 2025) initial-condition generator.

Samples phase-space ICs for rotating, tidally perturbed King models and writes
them in Henon units alongside measured rotation kinematics.

Units of particles.csv
----------------------
particles.csv is the physical TIRO model under a single change of units: G = 1,
total mass 1, and one length unit chosen per realisation so that the
realisation's self-gravitational energy is U_self = -1/2 (virial radius 1).
The velocity unit is not chosen; it follows from the length unit as
sqrt(G M_GC / L).  The kinetic energy is therefore whatever the model has, and
K is close to but not exactly 1/4 (K/|U_self| is 0.500-0.502 for the models
of the paper, largest for the most tidally filled).  The two factors, the G
they were built with and the realised energies are written per realisation to
``henon_units.csv``; multiplying the file's positions and velocities by them
returns the physical model in pc and km/s.  See
:meth:`TiroInitialConditionSampler._rescale_to_henon_units`.

The degree of asynchronism zeta = omega^2/Omega^2 - 1 is set either directly
with --zeta (-1 is non-rotating, 0 is synchronous with the orbit, positive is
super-synchronous) or with --zeta_max, which spins the cluster as fast as it can
spin with its Jacobi surface still closed.  That limit is zeta_crit, the root of
E_J = 0 for a star at rest on the cluster boundary -- see ``critical_spin``. An explicit --zeta at or above zeta_crit is rejected: that surface is
open, so the model is unbound and its particles show super-escape Jacobi
energies at t = 0 through no fault of the escape diagnostic downstream. Pass
--allow_supercritical to sample one deliberately.

The host enters through nu
--------------------------
Two numbers reach TIRO from the host potential at the cluster's galactocentric
radius: the tidal strength epsilon = Omega^2/(4 pi G rho_0), and the galactic
potential coefficient nu, which weights the radial term of the perturbation

    a_pert = (9 eps / 2) [ -zeta (x^2 + y^2) + z^2 - nu x^2 ].

Those (x, y, z) are **unprimed**: the KRIOS convention across this project is
primed for the host potential (host at r' = 0, cluster centre at
r'_GC = (R, 0, 0)) and unprimed for the cluster potential (cluster at r = 0),
so r = r' - r'_GC and everything TIRO computes is a function of r.  Nothing in
this script needs r' -- the host is fully represented by the two scalars above
-- but the distinction matters for the two rotations folded into a_pert, which
are about different axes: the orbital Omega about the host axis, giving the
tidal -nu x^2 + z^2 part, and the cluster's own spin omega^2 = (1 + zeta)Omega^2
about the cluster axis, giving the -zeta (x^2 + y^2) part.  ``jacobi_escape``
sets both out under "Coordinates" and "The centrifugal term".

nu is not a free knob and it is not 3.  ``host_potential`` defines it as
1 - R Phi''/Phi', and for a spherical host that is identically

    nu = 3 - dlnM/dlnR = 3 (1 - rho(R)/rho_bar(R)),

the generalised Jacobi denominator: the tidal radius is
r_J^3 = G m/(Omega^2 - Phi'') = R^3 m/(nu M(<R)), so the textbook factor of 3 in
r_J = R (m/3M)^(1/3) is really nu, and equals 3 only where the host has no mass
outside the orbit.  (The two expressions agree to 1e-14 -- see
``jacobi_escape.nu_tidal``, which computes nu from the mass profile while
``host_potential`` gets it from gala's Hessian.)

For the spherical Milky Way host nu runs 1.6-1.9 over 3-20 kpc, so every model
built here is ~20% more tidally extended than a Kepler point mass of the same
enclosed mass would make it, and correspondingly harder to spin apart: zeta_crit
scales with how much room the Jacobi surface has.  The limit nu -> 0 (a
homogeneous core, dlnM/dlnR -> 3) is the interesting one -- the radial tidal
field stops shearing, r_J diverges, and there is no L1 for the criticality
search to find.  A satellite there is tidally protected rather than stripped,
so it is refused up front rather than left to fail inside brentq; see
:func:`assert_tidal_field_shears`.

M_GC sets the physical scale
----------------------------
The cluster mass --M_GC and the central density --rho_0 together fix the King
radius through r_0^3 = M_GC/(rho_norm M_hat), where M_hat is the model's
integrated dimensionless mass.  epsilon = Omega^2/(4 pi G rho_0) does not
contain M_GC, so at fixed rho_0 the mass never reaches the dimensionless model:
(psi, epsilon, zeta, nu), zeta_crit and everything in Henon units are unchanged,
and the mass acts as a pure similarity rescaling of the physical scales, with
r_0 and r_hm going as M_GC^(1/3) and sigma likewise.  The Jacobi radius
r_J = (G M_GC/(nu Omega^2))^(1/3) scales the same way, so the tidal filling
factor r_hm/r_J is mass-invariant too -- raising the mass at fixed rho_0 does
not make a model any easier or harder to strip.

Where the mass does bite is the escape diagnostics and the clock.  E_crit, the
L1 potential and the barycentre fraction mu = M_GC/(M_GC + M_host) all come out
of the cluster-host three-body problem, which knows the mass ratio, so the E_J
and E_tilde columns of particle_energies.csv genuinely differ at a different
M_GC; and t_rh ~ sqrt(r_hm^3/(G M_GC)), which collate_ics_table reports, goes as
M_GC^0 only because r_hm carries the mass -- at fixed rho_0 it is independent of
M_GC, but at fixed r_hm it is not.

Outputs, per realisation
------------------------
``particles.csv``          the KRIOS input.  Fixed, headerless column layout;
                           nothing may be added to it.
``particle_energies.csv``  per-particle escape diagnostics -- id, the same
                           Henon coordinates, E_J and two normalised forms of
                           it.  See
                           :meth:`TiroInitialConditionSampler._jacobi_energies`.
``parameters.csv``,        the model's inputs and its derived physical scales,
``physical_units.csv``     including the constants the E_tilde columns are
                           divided by.  physical_units.csv is a property of
                           the model and identical across its seeds.
``henon_units.csv``        the change of units behind this realisation's
                           particles.csv (pc per length unit, km/s per velocity
                           unit, the G used) and its realised K, U_self and
                           U_ext.  Differs from seed to seed.
``sampling_warnings.csv``  written in the model directory, one level above the
                           seeds, only if a realisation's density envelope was
                           exceeded during sampling.  See
                           :func:`report_envelope_violations`.
"""

import argparse
import os
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

# Optional house style: point MPLSTYLE at a matplotlib style file to use it.
if os.environ.get("MPLSTYLE"):
    try:
        matplotlib.style.use(os.environ["MPLSTYLE"])
    except OSError:
        pass

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.integrate import cumulative_trapezoid, dblquad, tplquad
from scipy.spatial import cKDTree
from scipy.special import lambertw
from astropy import units as u
from astropy.constants import G as G_apy

import tiro_path  # noqa: F401  (puts the TIRO submodule on sys.path)
from TIRO import Model
from critical_spin import (boundary_jacobi_energy, critical_zeta, l1_radius,
                           tidal_strength)
from host_potential import make_host
from jacobi_escape import (NEWTON_G, barycentre_fraction, corotation_potential,
                           critical_energy, plane_potential_maximum,
                           tilde_energy)

# The one gravitational constant behind the Henon velocity unit, in
# pc (km/s)^2 / Msun.  It is astropy's G, the same constant vel_scale_inv_kms is
# built with and the one jacobi_escape.NEWTON_G is taken from, and it is written
# to henon_units.csv so a consumer never has to guess which G was used.
_G_PC_KMS2_MSUN = float(G_apy.to_value(u.pc * (u.km / u.s)**2 / u.Msun))

_DEFAULT_M_GC = 2.0e5
_DEFAULT_RHO_0 = 1e2
_DEFAULT_R_GAL = 10.0
_DEFAULT_PSI = 3
# Host galactic potential: "kepler" (point mass, so nu = 3 - dlnM/dlnR = 3
# exactly) or "mw2022_sph" (the spherical components of MilkyWayPotential2022 at
# r_gal, where nu is 1.6-1.9). The host sets both nu and Omega^2 (hence
# epsilon).
_DEFAULT_HOST = "mw2022_sph"
# Degree of asynchronism, zeta = omega^2/Omega^2 - 1, when --zeta_max is not
# used. -1 is the non-rotating case (omega = 0), 0 is synchronous rotation.
_DEFAULT_ZETA = -1.0
# --zeta_max uses zeta = _ZETA_SAFETY * zeta_crit. Exactly at zeta_crit the
# psi = 0 surface touches the saddle, external_gradient has a double root, and
# assert_jacobi_surface_closed cannot confirm the surface is closed; backing off
# by a fraction of a percent keeps the model maximally spinning *and* verifiably
# bound. Set to 1.0 to sit exactly on the critical curve (the check will fail).
_ZETA_SAFETY = 0.99
# Angular directions probed per radius when building the density envelope, and
# the margin applied to the resulting maximum.  See _prepare_shells: the
# envelope has to bound rho over the whole shell or the rejection sampling
# silently stops being rejection sampling.
_SHELL_ANGLE_SAMPLES = 384
_SHELL_ENVELOPE_SAFETY = 1.05
# (theta, phi) of the x, y and z axes, probed in every shell in addition to the
# random directions: the density at fixed radius peaks on the tidal (x) axis,
# sharply so in the outer shells, and random directions alone miss that peak.
_SHELL_AXIS_DIRECTIONS = ((np.pi / 2.0, 0.0), (np.pi / 2.0, np.pi / 2.0),
                          (0.0, 0.0))


@njit(parallel=True, fastmath=True)
def calc_pe_numba(pos, masses):
    """Sum all N*(N-1)/2 unique gravitational PE contributions (G = 1 units)."""
    n = pos.shape[0]
    total_pe = 0.0
    for i in prange(n):
        local_pe = 0.0
        for j in range(i + 1, n):
            dx = pos[i, 0] - pos[j, 0]
            dy = pos[i, 1] - pos[j, 1]
            dz = pos[i, 2] - pos[j, 2]
            inv_dist = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
            local_pe -= masses[i] * masses[j] * inv_dist
        total_pe += local_pe
    return total_pe


@njit(parallel=True, fastmath=True)
def calc_specific_potential_numba(pos, masses):
    """Per-particle specific self-potential, sum_j!=i m_j/|r_i - r_j| (G = 1).

    The companion of :func:`calc_pe_numba`, which sums the same pairs into one
    total; this keeps them per particle because Weatherford et al. (2024)
    Eq. (5) needs Phi_GC at each star, not the cluster's binding energy.  Same
    O(N^2) cost, so it roughly doubles the pipeline's pair work.

    Returned unsigned and without G: the caller multiplies by -G in whatever
    units it is working in.  Softening is deliberately absent -- these are the
    exact pair sums for the realisation as written, which is the point of using
    them rather than the model's own analytic Phi_GC.
    """
    n = pos.shape[0]
    out = np.zeros(n)
    for i in prange(n):
        total = 0.0
        for j in range(n):
            if j == i:
                continue
            dx = pos[i, 0] - pos[j, 0]
            dy = pos[i, 1] - pos[j, 1]
            dz = pos[i, 2] - pos[j, 2]
            total += masses[j] / np.sqrt(dx * dx + dy * dy + dz * dz)
        out[i] = total
    return out


@njit(fastmath=True)
def calc_external_pe_numba(pos, masses, epsilon, zeta, nu):
    """Per-particle sum of TIRO external perturbation potential m_i * a_pert(r_i).

    a_pert = (9*eps/2) * [-zeta*(x^2+y^2) + z^2 - nu*x^2], matching NBody.py's
    potential_integrand convention.  ``pos`` is unprimed (cluster-centred), the
    only frame this function knows about.

    The three terms are one tide and one centrifugal piece, not two of each:
    -nu*x^2 + z^2 is the host tide plus the orbital centrifugal term already
    combined (the y^2 parts of those two cancel exactly along a circular orbit),
    while -zeta*(x^2+y^2) is the *asynchronous* part of the cluster's own spin,
    about the cluster axis rather than the host axis.  In physical units the
    whole perturbing potential is

        Phi_pert(r) = (Omega^2/2) [ -zeta (x^2+y^2) + z^2 - nu x^2 ],

    whose spin term is -(1/2)(omega^2 - Omega^2)(x^2+y^2) with
    omega^2 = (1+zeta)Omega^2.  a_pert is that same potential in TIRO's units --
    a*Phi_pert with lengths in King radii, where a is the DF's inverse velocity
    scale and r_0^2 = 9/(4*pi*a*G*rho_0) (Arditi & Varri 2025, Sec. 2.3) -- and
    the 9/2 out front is exactly that substitution: a*(Omega^2/2)*r_0^2 =
    (9/2)*Omega^2/(4*pi*G*rho_0) = 9*eps/2.  The spin term vanishes at zeta = 0,
    where the cluster is synchronous and there is only one rotation to speak of.
    """
    n = pos.shape[0]
    total = 0.0
    coeff = 4.5 * epsilon
    for i in range(n):
        x = pos[i, 0]
        y = pos[i, 1]
        z = pos[i, 2]
        a_pert = coeff * (-zeta * (x * x + y * y) + z * z - nu * x * x)
        total += masses[i] * a_pert
    return total


def spherical_to_cartesian(r, theta, phi):
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    return np.array([x, y, z])


def assert_tidal_field_shears(nu, host_name, r_gal_kpc):
    """Refuse a host whose radial tidal field does not shear at ``r_gal_kpc``.

    nu = 3 - dlnM/dlnR is the generalised Jacobi denominator (see the module
    docstring): the tidal radius goes as nu^(-1/3), so nu -> 0 -- a homogeneous
    core, local density equal to the mean interior density -- pushes L1 to
    infinity, and nu < 0 turns the radial tidal term compressive.  In neither
    case is there a saddle for ``critical_spin.l1_radius`` to find: its scan
    expands to 1e8 King radii and then raises.

    This is a real regime, not a pathology to be coded around -- a satellite
    inside a constant-density core is tidally protected, which is the standard
    reason cored dwarfs survive pericentre passages that would shred them in a
    cuspy host.  It is simply outside what a TIRO model describes, so it is
    reported here with the reason rather than 1e8 King radii later as a failed
    scan.

    Neither host shipped in ``host_potential`` reaches it: Kepler is nu = 3 by
    construction and the spherical Milky Way stays in 1.6-2.4 from 0.2 to 100
    kpc.  The check exists for hosts added later.  The condition that actually
    binds in practice is the asynchronous one -- see
    :func:`assert_l1_saddle_exists`.
    """
    if not np.isfinite(nu):
        raise ValueError(
            f"host '{host_name}' gives a non-finite nu at r_gal = "
            f"{r_gal_kpc} kpc.")
    if nu <= 0.0:
        raise ValueError(
            f"host '{host_name}' has nu = {nu:.4f} <= 0 at r_gal = "
            f"{r_gal_kpc} kpc (dlnM/dlnR = {3.0 - nu:.4f} >= 3, i.e. the local "
            f"density is at or above the mean interior density).  The radial "
            f"tidal field does not shear there, the Jacobi radius r_J ~ "
            f"nu^(-1/3) diverges, and there is no L1 saddle -- the cluster is "
            f"tidally protected rather than truncated, which is a physical "
            f"regime but not one a TIRO model represents.  Move r_gal outside "
            f"the core.")


def assert_l1_saddle_exists(nu, zeta):
    """Require nu + zeta > 0, the condition for the model to have an L1 at all.

    TIRO's perturbation carries the tidal and asynchronous-centrifugal terms
    together,

        a_pert = (9 eps/2) [ -zeta (x^2 + y^2) + z^2 - nu x^2 ],

    so along the host-cluster axis the two combine into a single coefficient,
    -(nu + zeta) x^2.  Everything the notes on a general spherical host say
    about nu therefore applies to **nu + zeta** for a model that is not
    synchronously rotating:

      * zeta = 0 (synchronous) recovers the classical problem, and the model's
        L1 is the generalised Jacobi radius r_J = R (M_GC/(nu M(<R)))^(1/3).
        For a Kepler host at 8 kpc, where that reduces to R (M_GC/3M)^(1/3),
        the integrated model gives 65.93842 pc against 65.93802 pc predicted --
        6 parts in a million.
      * r_L1 scales as (nu + zeta)^(-1/3) off that point.  For the psi = 3,
        2e5 Msun, rho_0 = 1e3, 5 kpc reference model the integrated r_L1 and
        the prediction agree to better than 0.03% over the whole usable range,
        zeta = -1 (116.72 pc) through zeta = 0 (85.16 pc) to 0.99 zeta_crit =
        80.2 (23.104 pc against 23.111 pc predicted).
      * nu + zeta <= 0 has no saddle, exactly as nu <= 0 has none in the
        synchronous problem.  Checked: at psi = 3, eps = 1.58e-5, zeta = -1,
        nu = 1.05 puts L1 at 80.6 r_0 while nu = 0.99 has none.

    A slowly spinning cluster (zeta -> -1) is being held together against a
    *weaker* effective tide than a synchronous one, because in the co-rotating
    frame it lacks the centrifugal support its own spin would supply, so its L1
    recedes.  Where nu < 1 -- a host steeper than isothermal -- that pushes the
    saddle away entirely and a non-rotating model has no tidal boundary.  Both
    ``host_potential`` hosts have nu > 1.6, so this never fires for them.
    """
    nu_eff = nu + zeta
    if nu_eff <= 0.0:
        raise ValueError(
            f"nu + zeta = {nu_eff:+.4f} <= 0 (nu = {nu:.4f}, zeta = "
            f"{zeta:g}): the coefficient of x^2 in the TIRO perturbation is "
            f"-(nu + zeta), so the effective potential has no maximum along "
            f"the host-cluster axis and the model has no L1 saddle.  The "
            f"cluster spins too slowly for this host's tidal field to truncate "
            f"it: raise zeta above {-nu:.4f}, or move to a smaller r_gal where "
            f"nu is larger.")
    return nu_eff


def host_tidal_diagnostics(host, r_gal_kpc, m_gc_msun):
    """Jacobi-radius diagnostics for ``host`` at ``r_gal_kpc``, as a dict.

    Everything the notes on a general spherical host say is worth carrying
    alongside nu, computed two independent ways so a disagreement is visible:

    ``nu``            3 - dlnM/dlnR, from ``host.nu`` (gala's Hessian).
    ``dlnm_dlnr``     the logarithmic mass slope, 3 - nu.
    ``r_jacobi_pc``   r_J = (G M_GC/(nu Omega^2))^(1/3), the generalised tidal
                      radius -- what the model's own L1 comes out at when the
                      cluster rotates synchronously (zeta = 0).
    ``r_jacobi_kepler_pc``
                      the same with nu replaced by 3 -- what assuming a point-
                      mass host would have given, for the size of the error.
    ``lambda_1_over_nu_omega2``
                      largest eigenvalue of the co-rotating tidal tensor divided
                      by nu Omega^2.  Exactly 1 for a spherical host; a
                      departure means the host is flattened and the single
                      number nu no longer describes its tidal field, which is
                      the assumption TIRO's a_pert is built on.

    :func:`jacobi_radius_for_zeta` applies the asynchronous correction.
    """
    nu = float(host.nu(r_gal_kpc))
    omega2 = host.omega2(r_gal_kpc)
    m_gc = m_gc_msun * u.Msun

    r_j = ((G_apy * m_gc / (nu * omega2))**(1.0 / 3.0)).to_value(u.pc)
    r_j_kepler = ((G_apy * m_gc / (3.0 * omega2))**(1.0 / 3.0)).to_value(u.pc)
    lam1 = host.tidal_eigenvalue(r_gal_kpc)
    lam1_ratio = float((lam1 / (nu * omega2)).decompose().value)

    return {
        "nu": nu,
        "dlnm_dlnr": 3.0 - nu,
        "r_jacobi_pc": float(r_j),
        "r_jacobi_kepler_pc": float(r_j_kepler),
        "lambda_1_over_nu_omega2": lam1_ratio,
    }


def jacobi_radius_for_zeta(r_jacobi_pc, nu, zeta):
    """r_J with the asynchronous centrifugal term folded in: nu -> nu + zeta.

    ``r_jacobi_pc * (nu / (nu + zeta))^(1/3)`` -- the leading-order prediction
    for the L1 radius of a TIRO model spinning at zeta, and the number the
    integrated model's own r_L1 is reported against.  See
    :func:`assert_l1_saddle_exists` for the derivation and the accuracy.
    """
    return float(r_jacobi_pc) * (nu / assert_l1_saddle_exists(nu, zeta))**(
        1.0 / 3.0)


def assert_jacobi_surface_closed(model, zeta):
    """Return the model's tidal radius r_L1, raising if its Jacobi surface is open.

    The test is the Jacobi energy of a star at rest on the cluster's own
    boundary (:func:`critical_spin.boundary_jacobi_energy`): negative means the
    zero-velocity surface closes around the cluster and every star in the model
    is bound, positive means the psi = 0 surface has opened past the L1 saddle
    and the edge of the model is already outside it.

    ``Model.tidal_radius()`` is not used for this: its brentq bracket
    [r_trunc, 200] misses the saddle once fast rotation has pulled L1 inside
    r_trunc, and it can only answer yes or no.  E_J answers with a number, and
    it is the same number :func:`critical_spin.critical_zeta` is the root of,
    so the check and the search cannot disagree about where zeta_crit is.
    """
    r_l1 = l1_radius(model)
    e_j = boundary_jacobi_energy(model, r_l1=r_l1)
    if e_j >= 0.0:
        raise ValueError(
            f"zeta = {zeta:g} is at or above zeta_crit for this "
            f"(psi, epsilon, nu): a star at rest on the cluster boundary has "
            f"E_J = {e_j:+.4f} >= 0, so the Jacobi surface is open, the model "
            f"is unbound and it is not a valid initial condition.  Pass "
            f"--allow_supercritical to sample it anyway.")
    return r_l1


class TiroInitialConditionSampler:
    """Sample TIRO ICs and convert them to Henon units."""

    def __init__(
        self,
        n_particles,
        psi_central=_DEFAULT_PSI,
        zeta=None,
        zeta_max=False,
        r_gal_kpc=_DEFAULT_R_GAL,
        m_gc_msun=_DEFAULT_M_GC,
        rho_0_msun_pc3=_DEFAULT_RHO_0,
        host=_DEFAULT_HOST,
        zeta_safety=_ZETA_SAFETY,
        allow_supercritical=False,
        verbose=True,
    ):
        self.n = n_particles
        self.psi_central = psi_central
        self.zeta_max = bool(zeta_max)
        self.zeta_safety = float(zeta_safety)
        self.allow_supercritical = bool(allow_supercritical)
        if self.zeta_max and zeta is not None:
            raise ValueError(
                f"pass either zeta (got {zeta}) or zeta_max, not both: "
                "zeta_max sets zeta from zeta_crit.")
        self.zeta_requested = None if self.zeta_max else (
            _DEFAULT_ZETA if zeta is None else float(zeta))
        # omega^2 = (1+zeta)*Omega^2, so zeta < -1 is unphysical.
        if self.zeta_requested is not None and self.zeta_requested < -1.0:
            raise ValueError(
                f"zeta must be >= -1 (got {self.zeta_requested}); "
                "omega^2 = (1+zeta)*Omega^2 would be negative.")
        self.r_gal_kpc = r_gal_kpc
        self.m_gc_msun = m_gc_msun
        self.rho_0_msun_pc3 = rho_0_msun_pc3
        # Host potential sets both nu and Omega^2 (hence epsilon) at r_gal.
        # nu = 3 - dlnM/dlnR is the generalised Jacobi denominator, so it has to
        # be positive for the model to have a tidal boundary at all.
        self.host = make_host(host)
        self.host_name = self.host.name
        self.nu = self.host.nu(self.r_gal_kpc)
        assert_tidal_field_shears(self.nu, self.host_name, self.r_gal_kpc)
        self.tidal = host_tidal_diagnostics(self.host, self.r_gal_kpc,
                                            m_gc_msun)
        # A spherical host has lambda_1 = nu Omega^2 identically; anything else
        # means one number no longer describes the tidal field and TIRO's
        # a_pert -- built from nu alone -- is not the right perturbation.
        if abs(self.tidal["lambda_1_over_nu_omega2"] - 1.0) > 1e-6:
            warnings.warn(
                f"host '{self.host_name}' has lambda_1 / (nu Omega^2) = "
                f"{self.tidal['lambda_1_over_nu_omega2']:.6f} at r_gal = "
                f"{self.r_gal_kpc} kpc, not 1: the tidal tensor is not that of "
                "a spherical host, so nu does not capture it and the TIRO "
                "perturbation is being applied outside its assumptions.")
        self.verbose = verbose

        self.masses = np.ones(self.n) / self.n
        self.phys = {}

        if self.verbose:
            print("[1/4] Computing tidal strength parameter epsilon...")
        self._compute_epsilon()
        eps = self.phys["epsilon"]

        # zeta is either solved for (zeta_max: the fastest spin that keeps the
        # Jacobi surface closed) or taken as given and checked against that same
        # limit.  zeta = -1 is non-rotating, omega = sqrt(4*pi*eps*(1+zeta)) = 0.
        self.zeta_crit = None
        if self.zeta_max:
            if self.verbose:
                print("      Solving for zeta_crit at this epsilon...")
            self.zeta_crit = critical_zeta(self.psi_central, eps, self.nu)
            self.zeta = self.zeta_safety * self.zeta_crit
        else:
            self.zeta = self.zeta_requested
            self._reject_supercritical_zeta(eps)
        # The saddle has to exist before anything below is meaningful: along the
        # host-cluster axis the tidal and asynchronous-centrifugal terms combine
        # into -(nu + zeta) x^2, so nu + zeta > 0 is the L1 existence condition.
        self.nu_eff = assert_l1_saddle_exists(self.nu, self.zeta)
        self.tidal["nu_eff"] = self.nu_eff
        self.tidal["r_jacobi_zeta_pc"] = jacobi_radius_for_zeta(
            self.tidal["r_jacobi_pc"], self.nu, self.zeta)

        # chi = omega^2/(4 pi G rho_0) = epsilon*(1+zeta), from Arditi & Varri
        # (2025) equations (15), (16) and (23) (chi - eps = zeta*eps).
        self.chi = max(eps * (1.0 + self.zeta), 0.0)
        # Internal spin rate in units of sqrt(G*rho_0); omega^2 = 4*pi*chi
        # (NBody.py:21). This is the model quantity: it is what is written to
        # physical_units.csv and consumed downstream. It is NOT the rate to use
        # when adding omega x r to the sampled velocities -- those live in the
        # model's own velocity units, where the same rotation has rate
        # self.omega_vel_units below. See _sample_velocities for the derivation.
        self.omega = np.sqrt(4.0 * np.pi * self.chi)
        # The same rigid rotation expressed in the sampler's velocity units
        # (velocities in units of a^(-1/2), lengths in King radii r_0).
        self.omega_vel_units = 3.0 * np.sqrt(self.chi)

        tag = (f"tiro_ics"
               f"_N{self.n}_psi{self.psi_central}_zeta{self.zeta:.1f}"
               f"_host{self.host_name}_nu{self.nu:.3f}"
               f"_mgc{self.m_gc_msun:.3g}"
               f"_rho0{self.rho_0_msun_pc3:.0e}_rgal{self.r_gal_kpc}")
        self.out_dir = Path(tag)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        if self.verbose:
            if self.zeta_max:
                mode = (f"maximally spinning "
                        f"(zeta = {self.zeta_safety:g} * zeta_crit)")
            elif self.zeta == -1.0:
                mode = "non-rotating (zeta = -1)"
            elif self.zeta == 0.0:
                mode = "synchronous (zeta = 0, omega = Omega)"
            else:
                mode = f"asynchronous (zeta = {self.zeta:g})"
            print(f"      Mode: {mode}")
            print(f"      host potential               = {self.host_name}")
            print(f"      dlnM/dlnR at r_gal           = "
                  f"{self.tidal['dlnm_dlnr']:.4f}")
            print(f"      nu = 3 - dlnM/dlnR           = {self.nu:.4f}")
            print(
                f"      r_J = (G M_GC/(nu Omega^2))^(1/3) = "
                f"{self.tidal['r_jacobi_pc']:.2f} pc "
                f"({self.tidal['r_jacobi_pc'] / self.tidal['r_jacobi_kepler_pc']:.3f}"
                f"x the Keplerian nu = 3 value)")
            print(f"      epsilon                      = {eps:.3e}")
            if self.zeta_crit is not None:
                print(f"      zeta_crit                    = "
                      f"{self.zeta_crit:.4f}")
            print(f"      zeta                         = {self.zeta:.4f}")
            print(f"      nu + zeta (L1 coefficient)   = {self.nu_eff:.4f}")
            print(f"      r_J(nu + zeta)               = "
                  f"{self.tidal['r_jacobi_zeta_pc']:.2f} pc")
            print(f"      omega = sqrt(4*pi*eps*(1+zeta)) = {self.omega:.4f}")

        if self.verbose:
            print(f"[2/4] Integrating TIRO model "
                  f"(psi={self.psi_central}, eps={eps:.2e}, "
                  f"zeta={self.zeta:.4f}, nu={self.nu})...")
        self.model = Model([self.psi_central, eps, self.zeta, self.nu])
        self.model.integrate()

        # Refuse to sample a model whose Jacobi surface has opened: above
        # zeta_crit the particles are genuinely unbound at t = 0.
        self.r_tidal_dimless = None
        if self.allow_supercritical:
            try:
                self.r_tidal_dimless = assert_jacobi_surface_closed(
                    self.model, self.zeta)
            except ValueError as exc:
                warnings.warn(f"--allow_supercritical: {exc}")
        else:
            self.r_tidal_dimless = assert_jacobi_surface_closed(
                self.model, self.zeta)
        if self.verbose and self.r_tidal_dimless is not None:
            print(f"      Jacobi surface closed; r_tidal = "
                  f"{self.r_tidal_dimless:.4f} r_0 "
                  f"(r_trunc = {self.model.r_trunc:.4f} r_0)")

        if self.verbose:
            print("[3/4] Deriving physical units and enclosed mass scales...")
        self._compute_physical_units()

        if self.verbose:
            print("Initialisation complete.\n")

    def _reject_supercritical_zeta(self, eps):
        """Refuse a requested zeta at or above zeta_crit(psi, eps, nu).

        :func:`assert_jacobi_surface_closed` catches the same models further
        down, but only once the model has been integrated and without a number
        to compare against -- brentq failing to bracket a root is a thin way to
        tell a user their zeta was 3x too big.  Solving for zeta_crit up front
        lets the error say by how much.

        The solve is skipped entirely under ``allow_supercritical``: it is the
        expensive part of setup and nothing would be done with the answer.
        """
        if self.allow_supercritical:
            return
        if self.verbose:
            print(f"      Solving for zeta_crit to check zeta = "
                  f"{self.zeta:g}...")
        try:
            self.zeta_crit = critical_zeta(self.psi_central, eps, self.nu)
        except (ValueError, RuntimeError) as exc:
            # zeta_crit out of reach (every zeta >= -1 super-critical, or the
            # critical-curve solve did not converge).  The closed-surface check
            # on the integrated model is the ground truth anyway, so fall back
            # to it rather than refusing a zeta that may well be fine.
            warnings.warn(f"could not determine zeta_crit ({exc}); falling "
                          "back to the Jacobi-surface check on the model.")
            return
        if self.zeta >= self.zeta_crit:
            raise ValueError(
                f"zeta = {self.zeta:g} is at or above zeta_crit = "
                f"{self.zeta_crit:.4f} for psi = {self.psi_central:g}, "
                f"epsilon = {eps:.3e}, nu = {self.nu:.4f}: the Jacobi surface "
                f"is open, so the model is unbound and is not a valid initial "
                f"condition.  Use --zeta_max for the largest usable zeta, or "
                f"--allow_supercritical to sample this one anyway.")

    def _compute_epsilon(self):
        """epsilon = Omega^2/(4 pi G rho_0), Omega^2 = Phi'(R_gal)/R_gal."""
        self.phys["epsilon"] = float(
            tidal_strength(self.host, self.r_gal_kpc, self.rho_0_msun_pc3))

    def _compute_dimless_mass_rhm_sigma(self, n_r=80):
        """Total mass, half-mass radius, mass-weighted sigma via scipy.integrate.tplquad.

        Matches NBody.py: 8-fold octant symmetry, ψ from global_solution (full
        first-order correction), sigma clipped to 0 where ψ<=0.
        """
        r_trunc = self.model.r_trunc

        def _psi_pos(r, theta, phi):
            psi = float(self.model.global_solution(r, theta, phi))
            return psi if psi > 0.0 else 0.0

        def _mass_integrand(phi, theta, r):
            psi = _psi_pos(r, theta, phi)
            if psi <= 0.0:
                return 0.0
            return float(self.model.density(psi)) * r * r * np.sin(theta)

        def _sigsq_integrand(phi, theta, r):
            psi = _psi_pos(r, theta, phi)
            if psi <= 0.0:
                return 0.0
            sig = float(self.model.velocity_dispersion(psi))
            rho = float(self.model.density(psi))
            return sig * sig * rho * r * r * np.sin(theta)

        self.total_mass_dimless = 8.0 * tplquad(_mass_integrand, 0.0, r_trunc,
                                                0.0, 0.5 * np.pi, 0.0,
                                                0.5 * np.pi)[0]
        sigsq_times_M = 8.0 * tplquad(_sigsq_integrand, 0.0, r_trunc, 0.0,
                                      0.5 * np.pi, 0.0, 0.5 * np.pi)[0]
        self.sigma_global_dimless = float(
            np.sqrt(sigsq_times_M / self.total_mass_dimless))

        r_grid = np.linspace(0.0, r_trunc, n_r)
        dmdr = np.zeros(n_r)
        for i in range(1, n_r):
            r = r_grid[i]

            def _shell(phi, theta, _r=r):
                psi = _psi_pos(_r, theta, phi)
                if psi <= 0.0:
                    return 0.0
                return float(self.model.density(psi)) * np.sin(theta)

            shell = 8.0 * dblquad(_shell, 0.0, 0.5 * np.pi, 0.0,
                                  0.5 * np.pi)[0]
            dmdr[i] = r * r * shell
        M_cum = cumulative_trapezoid(dmdr, r_grid, initial=0.0)
        self.r_hm_dimless = float(
            np.interp(0.5 * self.total_mass_dimless, M_cum, r_grid))

    def _compute_physical_units(self):
        rho_0_phys = self.rho_0_msun_pc3 * u.Msun / u.pc**3
        m_gc = self.m_gc_msun * u.Msun
        dens_norm = rho_0_phys / self.model.density(self.model.param[0])

        if self.verbose:
            print("      -> Integrating total dimensionless mass...")
        self._compute_dimless_mass_rhm_sigma()

        r0_val = float(((m_gc / (dens_norm * self.total_mass_dimless)).to(
            u.pc**3)).value**(1.0 / 3.0))
        self.r_king = r0_val * u.pc
        self.r_hm = self.r_hm_dimless * self.r_king

        rho_si = rho_0_phys.to(u.kg / u.m**3)
        self.r_king_m = self.r_king.to(u.m)
        vel_scale_si = (9.0 /
                        (4.0 * np.pi * G_apy * rho_si * self.r_king_m**2)).to(
                            u.s**2 / u.m**2)
        vel_scale_inv_kms = vel_scale_si.to(u.s**2 / u.km**2)

        sigma_hat_sq = self.model.velocity_dispersion(self.model.param[0])**2
        sigma_0 = np.sqrt(sigma_hat_sq / vel_scale_si).to(u.km / u.s)
        sigma_hat_0 = np.sqrt(sigma_hat_sq)
        self.sigma_global = (self.sigma_global_dimless / sigma_hat_0) * sigma_0

        # NOTE: this is the TRUNCATION radius (where psi = 0 along the
        # spherical zeroth-order solution), not the tidal/Jacobi radius, which
        # would be model.tidal_radius(). It is exported below under both the
        # correctly named key "r_trunc_pc" and the misnamed key "r_tidal_pc",
        # which downstream analysis scripts read.
        r_trunc_phys = self.model.r_trunc * self.r_king
        m_gc_phys = (dens_norm * self.total_mass_dimless * self.r_king**3).to(
            u.Msun)

        # TIRO's own L1 saddle -- where this model's external gradient actually
        # vanishes, so it carries the cluster's non-spherical shape as well as
        # the rotation.  It is reported against r_J(nu + zeta) rather than
        # against r_J: the bare Jacobi radius is the synchronous (zeta = 0)
        # answer, and a model at zeta = -1 legitimately sits ~1.37x further out
        # for nu = 1.635.  Comparing to the uncorrected r_J would show a 37%
        # "discrepancy" that is really just the asynchronous centrifugal term.
        # Against the corrected prediction the agreement is better than 0.03%
        # from zeta = -1 all the way to 0.99 zeta_crit, so a ratio that is not
        # ~1.000 means something is wrong with nu, epsilon or the model, not
        # with the leading-order expansion.
        r_l1_pc = (None if self.r_tidal_dimless is None else float(
            self.r_tidal_dimless * self.r_king.value))

        self.phys.update({
            "r_king_pc":
            self.r_king.value,
            "r_trunc_pc":
            r_trunc_phys.value,
            # Same value as r_trunc_pc; misnamed but kept for consumers.
            "r_tidal_pc":
            r_trunc_phys.value,
            "log10_rt_div_r_king":
            np.log10(r_trunc_phys.value / self.r_king.value),
            "sigma_0_kms":
            sigma_0.value,
            "rho_0_msun_pc3":
            self.rho_0_msun_pc3,
            "dens_norm_msun_pc3":
            dens_norm.value,
            "vel_scale_inv_kms":
            vel_scale_inv_kms.value,
            "r_hm_pc":
            self.r_hm.value,
            "m_gc_phys_msun":
            m_gc_phys.value,
            "omega":
            self.omega,
            # Generalised Jacobi radius r_J = (G M_GC/(nu Omega^2))^(1/3) and
            # the nu = 3 point-mass-host value it replaces; see
            # host_tidal_diagnostics.
            "r_jacobi_pc":
            self.tidal["r_jacobi_pc"],
            "r_jacobi_kepler_pc":
            self.tidal["r_jacobi_kepler_pc"],
            # Same, with the asynchronous term folded in (nu -> nu + zeta);
            # this is the one r_l1_pc should be compared against.
            "r_jacobi_zeta_pc":
            self.tidal["r_jacobi_zeta_pc"],
            # The integrated model's own L1 radius, in pc (None for a
            # super-critical model, where the surface is open).
            "r_l1_pc":
            r_l1_pc,
        })

        if self.verbose and r_l1_pc is not None:
            print(f"      r_L1 (TIRO model)            = {r_l1_pc:.2f} pc "
                  f"({r_l1_pc / self.tidal['r_jacobi_zeta_pc']:.3f} x "
                  f"r_J(nu + zeta))")

    def _get_psi(self, r, theta, phi):
        return float(
            np.clip(self.model.global_solution(r, theta, phi), 0.0,
                    self.psi_central))

    def _get_rho(self, psi_arr):
        return np.clip(self.model.density(psi_arr), 0.0,
                       self.model.density(self.psi_central))

    def _get_sigma(self, psi_arr):
        return np.clip(
            self.model.velocity_dispersion(psi_arr),
            0.0,
            self.model.velocity_dispersion(self.psi_central),
        )

    def _prepare_shells(self):
        """Build the radial shells and the density envelope the sampler needs.

        Rejection sampling into shells is only correct if three conditions
        hold together.

        1. ``rho_max_in_shell[k]`` must bound rho over the **whole** shell --
           every radius in it and every direction -- because
           :meth:`_sample_positions` proposes a radius anywhere in the shell and
           accepts with probability ``rho/rho_max_in_shell[k]``.  rho falls
           steeply outward, so a bound taken at the shell's midpoint is exceeded
           at its inner edge, every proposal inside the midpoint is accepted
           unconditionally, and the realised profile comes out more centrally
           concentrated than the model.  This is a radial requirement and holds
           for a non-rotating model as much as for a spinning one.  rho
           decreases outward along every ray of a King-type model, so the
           envelope is taken at the shell's inner edge; a few interior radii
           are checked as well so that a non-monotonic ray would be caught
           rather than silently violating the bound.  The shells are narrow (a
           factor ~1.12 in radius), which keeps the acceptance rate high.

        2. The shell must be proposed with probability proportional to
           ``V_k rho_max_in_shell[k]``, not to ``V_k <rho>_k``.  Only then does
           the per-shell acceptance rate ``<rho>_k/rho_max_k`` cancel the
           proposal weight and leave P(land in shell k) proportional to
           ``V_k <rho>_k``, which is the mass.  Weighting by ``V_k <rho>_k``
           instead leaves a residual factor ``<rho>_k/rho_max_k`` that varies
           from shell to shell.

        3. The angular maximum has to be found, not hoped for.  At fixed radius
           psi, and so rho, peaks on the tidal (x) axis: -a_pert is largest
           there for any zeta >= -1 and nu > 0, and the cluster's own response
           has the same sign.  In the outer shells of a tidally filling model
           the peak is a narrow needle -- rho is already zero in most other
           directions -- which random directions alone miss: with 24 of them
           and a 1.05 margin the on-axis density exceeds the envelope by
           1.1-1.9 for the zeta = -1 model at 3 kpc and by factors of 5 to
           several thousand in the outermost shells of its 0.999 zeta_crit
           counterpart, leaving the tidal tips under-populated, and 384
           directions still leave 1.4-1.7.  So the principal axes are probed
           explicitly in every shell, and 384 random directions remain as a
           guard for anything the axes do not capture.
        """
        # Narrow shells, a factor ~1.12 in radius, so <rho>/rho_max stays close
        # to 1 and the acceptance rate with it.
        n_shells = max(int(np.ceil(1e-3 * self.n)), 100)

        # The boundary is direction-dependent (that is what the tidal and
        # centrifugal harmonics do to it), so take the largest one rather than
        # assuming the +x ray is it, or the outermost shell would clip whichever
        # direction reaches further.
        r_max = max(
            float(self.model.boundary(theta, phi))
            for theta, phi in ((np.pi / 2.0, 0.0), (np.pi / 2.0, np.pi / 2.0),
                               (0.0, 0.0), (np.pi / 4.0, np.pi / 4.0)))
        r_edges = np.geomspace(1e-5 * r_max, r_max, n_shells + 1)
        shell_vols = (4.0 / 3.0) * np.pi * (r_edges[1:]**3 - r_edges[:-1]**3)

        rho_max_in_shell = np.zeros(n_shells)
        for i in range(n_shells):
            # Radii to probe: the inner edge carries the maximum for a
            # monotonically decreasing rho, the rest guard against a ray that
            # is not monotonic.
            probe_radii = r_edges[i] + np.array(
                [0.0, 0.1, 0.35]) * (r_edges[i + 1] - r_edges[i])
            rho_max = 0.0
            for r in probe_radii:
                for theta, phi in _SHELL_AXIS_DIRECTIONS:
                    rho = self._get_rho(
                        np.array([self._get_psi(float(r), theta, phi)]))[0]
                    rho_max = max(rho, rho_max)
                for _ in range(_SHELL_ANGLE_SAMPLES):
                    theta = np.arccos(self.rng.uniform(-1.0, 1.0))
                    phi = self.rng.uniform(0.0, 2.0 * np.pi)
                    rho = self._get_rho(
                        np.array([self._get_psi(float(r), theta, phi)]))[0]
                    rho_max = max(rho, rho_max)
            rho_max_in_shell[i] = rho_max * _SHELL_ENVELOPE_SAFETY

        self.r_edges = r_edges
        self.rho_max_in_shell = rho_max_in_shell
        # Proposal weight V_k rho_max_k, so that multiplying by the acceptance
        # rate <rho>_k/rho_max_k leaves V_k <rho>_k -- the mass in the shell.
        weights = rho_max_in_shell * shell_vols
        total = weights.sum()
        if not (total > 0.0 and np.isfinite(total)):
            raise RuntimeError(
                "density envelope came out zero or non-finite over every "
                "shell; the model integration has probably failed.")
        self.shell_probs = weights / total

    def generate_realization(self, seed):
        if self.verbose:
            print(f"--- Generating Realisation (seed={seed}) ---")
            print("  -> Building density rejection-sampling shells...")

        self.rng = np.random.default_rng(seed)

        parent_tag = (f"tiro_ics"
                      f"_N{self.n}_psi{self.psi_central}_zeta{self.zeta:.1f}"
                      f"_host{self.host_name}_nu{self.nu:.3f}"
                      f"_mgc{self.m_gc_msun:.3g}"
                      f"_rho0{self.rho_0_msun_pc3:.0e}_rgal{self.r_gal_kpc}")
        self.out_dir = Path(parent_tag) / f"seed{seed}"
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self._prepare_shells()

        if self.verbose:
            print(f"  -> Rejection-sampling positions ({self.n} particles)...")
        self._sample_positions()

        if self.verbose:
            print("  -> Sampling velocities from distribution function...")
        self._sample_velocities()

        # Before the change of units, which mutates self.pos and self.vel in
        # place: the energies are computed from the sampled positions in King
        # radii and the sampled velocities in TIRO units.
        self.energies = self._jacobi_energies()

        if self.verbose:
            e_t = self.energies["E_tilde"]
            n_pos = int(np.count_nonzero(e_t > 0.0))
            print(f"      max E_J = "
                  f"{self.energies['E_J_kms2'].max():+.4f} (km/s)^2, "
                  f"max E_tilde = {e_t.max():+.4f}, "
                  f"{n_pos} particle(s) with E_tilde > 0")

        if self.verbose:
            print("  -> Converting to Henon units...")
        self._rescale_to_henon_units()

        if self.verbose:
            h = self.henon
            print(f"      1 length unit   = {h['pc_per_length_unit']:.6f} pc")
            print(f"      1 velocity unit = "
                  f"{h['kms_per_velocity_unit']:.6f} km/s")
            print(f"      K = {h['K']:.6f}, U_self = {h['U_self']:.6f}, "
                  f"U_ext = {h['U_ext']:+.6f}, "
                  f"K/|U_self| = {h['K_over_abs_U_self']:.6f}")

        if self.verbose:
            print("  -> Measuring rotation-over-dispersion kinematics...")

        kin = self._measure_rotation()

        if self.verbose:
            print(f"      <v_rot/sigma>  = {kin['rot_over_disp_mean']:+.4f} "
                  f"+/- {kin['rot_over_disp_mean_uncertainty']:.4f}")
            print(f"      stdev          =  {kin['rot_over_disp_stdev']:.4f} "
                  f"+/- {kin['rot_over_disp_stdev_uncertainty']:.4f}")

        self._plot_rotation_diagnostic(
            kin["rot_over_disp"],
            kin["rot_over_disp_mean"],
            kin["rot_over_disp_mean_uncertainty"],
            kin["rot_over_disp_stdev"],
            kin["rot_over_disp_stdev_uncertainty"],
        )

        kin["omega"] = self.omega
        self.kinematics = kin

    def _sample_positions(self):
        p_r = np.zeros(self.n)
        p_theta = np.zeros(self.n)
        p_phi = np.zeros(self.n)
        p_psi = np.zeros(self.n)
        resample = np.ones(self.n, dtype=bool)
        # Largest rho/rho_max met in this realisation; stays 0 if the envelope
        # held.  Reset here so one seed's violation is not carried to the next.
        self.envelope_violation = 0.0
        while np.any(resample):
            n_rem = int(resample.sum())
            idx = self.rng.choice(len(self.shell_probs),
                                  size=n_rem,
                                  p=self.shell_probs)
            r_in = self.r_edges[idx]
            r_out = self.r_edges[idx + 1]
            u_ = self.rng.random(n_rem)
            r_c = (r_in**3 + u_ * (r_out**3 - r_in**3))**(1.0 / 3.0)
            cos_t = self.rng.uniform(-1.0, 1.0, n_rem)
            theta_c = np.arccos(cos_t)
            phi_c = self.rng.uniform(0.0, 2.0 * np.pi, n_rem)
            psi_c = np.array([
                self._get_psi(r, t, p) for r, t, p in zip(r_c, theta_c, phi_c)
            ])
            rho_c = self._get_rho(psi_c)
            ratio = rho_c / self.rho_max_in_shell[idx]
            # The envelope must bound rho everywhere in the shell.  If it does
            # not, ratio > 1 and those proposals are accepted unconditionally --
            # which is no longer rejection sampling, and silently biases the
            # profile toward wherever the envelope is violated; see
            # _prepare_shells.  Cheap to check,
            # and a failure here is a real distributional error rather than a
            # tolerance issue.  It is recorded per realisation here and
            # reported once for the whole set of realisations by
            # report_envelope_violations, not once per seed.
            worst = float(ratio.max()) if ratio.size else 0.0
            if worst > 1.0:
                self.envelope_violation = max(self.envelope_violation, worst)
            accept = self.rng.random(n_rem) < ratio
            indices = np.where(resample)[0][accept]
            p_r[indices] = r_c[accept]
            p_theta[indices] = theta_c[accept]
            p_phi[indices] = phi_c[accept]
            self.p_psi = p_psi
            self.p_psi[indices] = psi_c[accept]
            resample[indices] = False
        self.pos = spherical_to_cartesian(p_r, p_theta, p_phi).T

    def _sample_velocities(self):
        # King DF weight: v^2 * [exp(psi - v^2/2) - 1], v_esc = sqrt(2*psi).
        v_esc = np.sqrt(np.maximum(2.0 * self.p_psi, 0.0))
        v_sq_star = 2.0 * (1.0 - lambertw(np.exp(1.0 - self.p_psi)).real)
        f_max = v_sq_star * (
            np.exp(np.maximum(self.p_psi - 0.5 * v_sq_star, 0.0)) - 1.0)

        v_final = np.zeros(self.n)
        resample = np.ones(self.n, dtype=bool)
        while np.any(resample):
            n_rem = int(resample.sum())
            v_c = self.rng.random(n_rem) * v_esc[resample]
            f_val = v_c**2 * (np.exp(self.p_psi[resample] - 0.5 * v_c**2) -
                              1.0)
            accept = self.rng.random(n_rem) < (f_val / f_max[resample])
            indices = np.where(resample)[0][accept]
            v_final[indices] = v_c[accept]
            resample[indices] = False

        cos_t = self.rng.uniform(-1.0, 1.0, self.n)
        theta = np.arccos(cos_t)
        phi = self.rng.uniform(0.0, 2.0 * np.pi, self.n)
        vx_cr = v_final * np.sin(theta) * np.cos(phi)
        vy_cr = v_final * np.sin(theta) * np.sin(phi)
        vz_cr = v_final * np.cos(theta)

        # Co-rotating (alpha, beta, z) -> inertial frame at t=0: add omega x r,
        # with omega along +z, so v_x -= omega*y and v_y += omega*x.
        #
        # The rate here must be in the SAME units as the sampled velocities,
        # which are in Arditi & Varri's (2025) a^(-1/2) units (the DF above is
        # sampled with v_esc = sqrt(2*psi)), while self.pos is in King radii
        # r_0. Their Section 2.3 sets r_0 = (9 / (4 pi a G rho_0))^(1/2), and
        # their equations (15)/(23) give chi = omega^2/(4 pi G rho_0) =
        # epsilon*(1+zeta), so a rigid rotation at rate omega has speed
        #
        #   v_rot = omega * r_0 * sqrt(a) * R
        #         = sqrt(4 pi G rho_0 chi) * sqrt(9/(4 pi a G rho_0)) * sqrt(a) * R
        #         = 3 * sqrt(chi) * R.
        #
        # NOT sqrt(4*pi*chi)*R = self.omega*R, which is too large by
        # sqrt(4*pi/9) = 1.1816 (40% too much rotational kinetic energy) and
        # realises the model above omega_crit, opening the zero-velocity
        # surface. Cross-check: NBody.py's kinetic_integrand pairs
        # (9/(4*pi))*r^2*sin^2(theta)*omega^2 with 3*sigma^2, i.e. the same
        # 9/(4*pi) conversion from omega^2 to velocity units; its
        # potential_integrand carries the matching (9/(8*pi)).
        vel = np.zeros((self.n, 3))
        vel[:, 0] = vx_cr - self.omega_vel_units * self.pos[:, 1]
        vel[:, 1] = vy_cr + self.omega_vel_units * self.pos[:, 0]
        vel[:, 2] = vz_cr
        self.vel = vel

    def _jacobi_energies(self):
        """Per-particle Jacobi energy and its normalised form.

        Returns a dict of ``(n,)`` arrays -- ``E_J_kms2`` and ``E_tilde`` -- and
        records the scalars behind them in ``self.phys``.  Written to
        ``particle_energies.csv``; nothing here touches ``particles.csv``, which
        stays exactly as KRIOS expects it.

        This is Weatherford et al. (2024) Eqs. (2)-(5) evaluated directly, with
        one Phi_eff throughout:

            Phi_eff(r') = Phi_GC(r) + Phi_host(|r' - r'_host|)
                          - (1/2)|Omega x r'|^2                        (5)
            E_J    = (1/2)|v|^2 + Phi_eff(r') - A                      (2)
            A      = max[Phi_eff(z' = 0)]                              (5)
            E_crit = Phi_eff(r'_L1) - A                                (4)
            E_tilde = (E_J - E_crit)/|E_crit|                          (3)

        with v the velocity in the frame rotating at the *orbital* Omega, A
        brute-forced by ``jacobi_escape.plane_potential_maximum`` and r'_L1
        solved by ``l1_distance``.

        One Phi_eff, one saddle, for any zeta
        -------------------------------------
        The single thing worth understanding here.  Eq. (5) contains Omega and
        no omega: the escape barrier is set by the host tide and the cluster's
        mass, not by how fast the cluster's figure spins.  So r'_L1, A and
        E_crit are all spin-independent, and the cluster's rotation enters only
        where it physically should -- through the stars themselves, which a
        rotating DF gives more azimuthal velocity and hence larger E_J.

        E_J is not taken from TIRO's psi, although that would be cheaper (O(N),
        no pair sum), because it is wrong for zeta != 0: TIRO's psi is built in
        the frame co-rotating with the cluster's *figure* at omega, so its
        saddle moves inward as (nu + zeta)^(-1/3) -- 23 pc against 85 pc at
        0.999 zeta_crit -- while Eq. (5)'s does not move at all, and E_tilde
        would become a ratio of quantities defined against different saddles.
        Eq. (2) is computed directly, at the cost of one O(N^2) pair sum.

        Phi_GC is the realisation's **own** self-potential, summed pair by pair
        by :func:`calc_specific_potential_numba` -- not the model's analytic
        Phi_GC, and not a point mass.  That is what
        ``jacobi_escape.effective_potential`` asks for, it needs no matching
        constant, and it cannot inherit any mismatch between the sampled
        particles and the model they were drawn from.  (Inverting TIRO's psi was
        tried: it reproduces -G M/r outside the cluster to 3e-5 and the pair sum
        to 0.1% over the outer half, but disagrees by ~12% in the core, and the
        pair sum is the one that is true by construction for the particles
        actually written out.)

        Frames and geometry
        -------------------
        ``self.pos`` is the unprimed, cluster-centred r in King radii and
        ``self.vel`` the *inertial* velocity in the cluster's centre-of-mass
        frame -- the generator has already added the figure rotation back in, so
        it is not the co-rotating velocity the DF was sampled with.  The
        conversion to Eq. (2)'s v is

            v = v_cf - Omega x r,

        the cluster's own orbital motion cancelling between the star and the
        frame, so only the unprimed r enters.  For zeta = 0 this returns TIRO's
        co-rotating velocity; for zeta != 0 it does not, and the difference is
        the spin, correctly counted once.

        Sign convention, and it is **E_tilde** that carries it, not E_J.  The
        threshold is E_J = E_crit, i.e. E_tilde = 0, and a star escapes when
        E_tilde > 0.  E_J itself is negative for essentially every bound star,
        because it is measured down from the maximum of Phi_eff on the plane;
        reading its sign as an escape criterion is the mistake
        ``jacobi_escape.tilde_energy`` warns about and would be wrong by one
        full unit of E_tilde.

        Anchors:

            E_tilde = 0   the star can reach L1 and leave
            E_tilde = 1   it can reach A, the maximum of Phi_eff on the plane

        These are not the anchors of a cluster-frame energy E_GC normalised by
        a tidal-boundary constant, a convention that puts the escape boundary
        at e = -1.  A cut written for one of the two normalisations is
        meaningless when applied to the other.
        """
        m_gc_msun = self.phys["m_gc_phys_msun"]

        # The host, handed over as the (Phi, M(<r), M_tot) triple rather than
        # left to jacobi_escape's built-in Milky Way, so that --host kepler is
        # actually Keplerian here.  M_tot decides whether the host recoils, and
        # so whether A sits at the equilateral L4 (point mass, nu = 3) or at L3
        # (extended halo) -- a ~1% difference in E_crit, all of it in A.
        phi_host, mass_host, m_host_total = self.host.jacobi_escape_host()
        omega_mag = float((np.sqrt(self.host.omega2(self.r_gal_kpc)) *
                           u.kpc).to_value(u.km / u.s))
        mu = barycentre_fraction(m_gc_msun, m_host_total)

        # Cached across realisations: A and E_crit depend only on (r_gal, M_GC,
        # host), all fixed for the life of the sampler, and the plane search
        # costs ~1 s.
        if getattr(self, "_critical_energy", None) is None:
            self._critical_energy = critical_energy(self.r_gal_kpc,
                                                    m_gc_msun,
                                                    omega_mag,
                                                    phi_host=phi_host,
                                                    mass_host=mass_host,
                                                    m_host_total=m_host_total)
            self._plane_max = plane_potential_maximum(
                self.r_gal_kpc,
                m_gc_msun,
                omega_mag,
                phi_host=phi_host,
                mass_host=mass_host,
                m_host_total=m_host_total)
        e_crit, a_ref, phi_l1_kms2, ell_l1_kpc = self._critical_energy
        _, r_a_kpc, phi_a_rad = self._plane_max

        # --- Phi_GC: the realisation's own self-potential, exactly ------------
        # jacobi_escape's G, in pc (km/s)^2 / Msun -- self.pos is in King radii
        # and r_king is in pc at this point, before _rescale_to_henon_units.
        # NEWTON_G is astropy's G, so Phi_GC shares one gravitational constant
        # with Phi_host, A, E_crit and the Henon velocity unit.
        g_pc = NEWTON_G * 1e3
        pos_pc = self.pos * self.r_king.value
        m_particle = np.full(self.n, m_gc_msun / self.n)
        phi_gc = -g_pc * calc_specific_potential_numba(pos_pc, m_particle)

        # --- geometry: unprimed r (cluster-centred) -> primed r' -------------
        # Origin on the rotation axis: the cluster sits at (1 - mu) R along +x
        # and the host at -mu R, so the host-to-particle distance is |r + R x|
        # whatever mu is, while the centrifugal term needs |r'| measured from
        # the axis.  mu = 0 for a non-recoiling host collapses both to the
        # host-centred case.
        pos_kpc = pos_pc * 1e-3
        r_axis = pos_kpc + np.array([(1.0 - mu) * self.r_gal_kpc, 0.0, 0.0])
        d_host = np.linalg.norm(pos_kpc + np.array([self.r_gal_kpc, 0.0, 0.0]),
                                axis=1)

        # --- velocity in the Omega-rotating frame ----------------------------
        # self.vel is the *inertial* velocity in the cluster's centre-of-mass
        # frame (the generator has already added the figure rotation omega x r
        # back in).  Transforming to the frame rotating at the orbital Omega:
        #
        #   v_rot = (v_cf + Omega x r'_GC) - Omega x r' = v_cf - Omega x r,
        #
        # the cluster's own orbital motion cancelling out, so only the unprimed
        # r enters and mu drops out.  Note this is *not* TIRO's co-rotating
        # velocity unless zeta = 0: for a fast rotator the spin shows up here as
        # genuine extra speed, which is exactly how it should enter E_J.
        vel_kms = self.vel / np.sqrt(self.phys["vel_scale_inv_kms"])
        omega_vec = np.array([0.0, 0.0, omega_mag])
        v_rot = vel_kms - np.cross(omega_vec, pos_kpc)

        # --- Eqs. (5), (2), (3) ---------------------------------------------
        phi_eff = (phi_host(d_host) + phi_gc -
                   0.5 * np.sum(np.cross(r_axis, omega_vec)**2, axis=-1))
        e_j = 0.5 * np.sum(v_rot**2, axis=-1) + phi_eff - a_ref
        e_tilde = tilde_energy(e_j, e_crit)

        u_r = corotation_potential(self.r_gal_kpc,
                                   omega_mag,
                                   phi_host=phi_host,
                                   mass_host=mass_host,
                                   m_cluster=m_gc_msun,
                                   m_host_total=m_host_total)

        self.phys.update({
            "r_l1_pc":
            ell_l1_kpc * 1e3,
            "a_ref_kms2":
            a_ref,
            "a_minus_u_kms2":
            a_ref - u_r,
            "a_r_over_rgal":
            r_a_kpc / self.r_gal_kpc,
            "a_phi_deg":
            np.degrees(phi_a_rad),
            "phi_l1_kms2":
            phi_l1_kms2,
            "e_crit_kms2":
            e_crit,
            "m_host_total_msun":
            (np.inf if m_host_total is None else float(m_host_total)),
            "barycentre_mu":
            mu,
        })

        return {"E_J_kms2": e_j, "E_tilde": e_tilde}

    def _rescale_to_henon_units(self):
        """Convert the sampled model to Henon units with one change of units.

        On entry ``self.pos`` is in King radii and ``self.vel`` in TIRO
        velocity units (inertial, cluster-centred).  Their physical values are
        ``pos * r_king_pc`` and ``vel / sqrt(vel_scale_inv_kms)``, which is what
        :meth:`_jacobi_energies` uses and is the model TIRO built.  This method
        expresses that same model in units with G = 1 and M_GC = 1.  Those two
        conditions leave exactly one free number, the length unit L:

            L       chosen so that the realisation's self-gravitational energy
                    is U_self = -1/2, i.e. its virial radius is 1;
            V       = sqrt(G M_GC / L), not chosen.

        So ``pos_pc = pos_file * L`` and ``vel_kms = vel_file * V`` hold
        particle by particle, and both factors are recorded in
        ``self.henon`` (written to henon_units.csv) together with the G that V
        was built with.  A consumer using a different G should rebuild V from
        L and M_GC with its own constant, or use the recorded V directly.

        Nothing is imposed on the velocities.  K comes out near 1/4 because
        the model is in equilibrium, not because it is set: K/|U_self| is the
        model's own virial ratio, and it exceeds 1/2 slightly where the tide
        matters.  The external energy does not enter the normalisation at all;
        it is reported, in the same units, as

            U_ext       = sum_i m_i Phi_pert(r_i), with
                          Phi_pert = (Omega^2/2)[-zeta(x^2+y^2) + z^2 - nu x^2];
            U_ext_tidal   its zeta = 0 part, the host tide plus the orbital
                          centrifugal term;
            U_ext_async   the rest, -(1/2)(omega^2 - Omega^2)(x^2 + y^2).

        Phi_pert is a potential of the frame co-rotating with the cluster's
        figure, while K here is inertial.  These are diagnostics, and
        2K + U_self + U_ext is not a virial sum in either frame.  The virial
        theorem of the co-rotating frame is 2T + U_self - 2 U_ext = 0 with T
        the co-rotating kinetic energy, and it is equivalent, up to the small
        tidal part, to the inertial 2K + U_self = 0 that the files satisfy to
        a few parts in 1e4.

        Why the velocities are not rescaled as well
        -------------------------------------------
        Setting K = 1/4 in addition to a potential energy of -1/2 would need a
        second, independent factor, and two independent factors are not a
        change of units: they alter the ratio of the model's velocity scale to
        its length scale.  For these models the size of that alteration would
        depend on the spin (up to 0.4% in velocity for the fastest rotators if
        U_ext were included in the potential energy), which would put a
        spurious offset between spinning models and their non-rotating
        controls.
        """
        r_king_pc = float(self.phys["r_king_pc"])
        m_gc_msun = float(self.phys["m_gc_phys_msun"])
        kms_per_tiro_velocity = 1.0 / np.sqrt(
            float(self.phys["vel_scale_inv_kms"]))

        # Self-gravity energy with G = 1, M = 1 and lengths in King radii; it
        # goes as 1/length, so 2 |U_self| King-radius units make U_self = -1/2.
        u_self_king = float(calc_pe_numba(self.pos, self.masses))
        length_factor = -2.0 * u_self_king
        pc_per_length_unit = r_king_pc / length_factor
        kms_per_velocity_unit = np.sqrt(_G_PC_KMS2_MSUN * m_gc_msun /
                                        pc_per_length_unit)
        velocity_factor = kms_per_tiro_velocity / kms_per_velocity_unit

        # External energy in TIRO units (velocity^2, lengths in King radii),
        # evaluated before the positions change; velocity_factor^2 takes any
        # specific energy from TIRO units to Henon units.
        eps = self.phys["epsilon"]
        u_ext = float(
            calc_external_pe_numba(self.pos, self.masses, eps, self.zeta,
                                   self.nu))
        u_ext_tidal = float(
            calc_external_pe_numba(self.pos, self.masses, eps, 0.0, self.nu))
        energy_factor = velocity_factor**2

        self.pos *= length_factor
        self.vel *= velocity_factor

        ke = float(0.5 * np.sum(self.masses * np.sum(self.vel**2, axis=1)))
        u_self = u_self_king / length_factor
        self.henon = {
            "pc_per_length_unit": pc_per_length_unit,
            "kms_per_velocity_unit": kms_per_velocity_unit,
            "msun_per_mass_unit": m_gc_msun,
            "myr_per_time_unit": float(
                (pc_per_length_unit * u.pc /
                 (kms_per_velocity_unit * u.km / u.s)).to_value(u.Myr)),
            "G_pc_kms2_per_msun": _G_PC_KMS2_MSUN,
            "K": ke,
            "U_self": u_self,
            "U_ext": u_ext * energy_factor,
            "U_ext_tidal": u_ext_tidal * energy_factor,
            "U_ext_async": (u_ext - u_ext_tidal) * energy_factor,
            "K_over_abs_U_self": ke / abs(u_self),
        }

    def _measure_rotation(self):
        X, Y, _ = self.pos.T
        v_X, v_Y, _ = self.vel.T

        R_proj = np.maximum(np.sqrt(X**2 + Y**2), 1e-30)
        omega = (X * v_Y - Y * v_X) / R_proj**2

        k_nn = 30
        tree = cKDTree(self.pos)
        _, idx = tree.query(self.pos, k=k_nn + 1)
        idx = idx[:, 1:]

        sigma_local = np.empty(len(self.pos))
        for i in range(len(self.pos)):
            nbr = idx[i]
            dv = self.vel[nbr] - np.mean(self.vel[nbr], axis=0)
            sigma_local[i] = np.sqrt(np.mean(dv**2))
        sigma_local = np.maximum(sigma_local, 1e-30)

        rot_over_disp = R_proj * omega / sigma_local

        # Normal-Inverse-Chi-Squared conjugate update. "Uninformed" prior N(0, 1)
        # enters as one pseudo-observation: mu_0=0, sigma_0^2=1, kappa_0=nu_0=1.
        n = rot_over_disp.size
        x_bar = float(np.mean(rot_over_disp))
        s_sq = float(np.var(rot_over_disp, ddof=1))
        mu_0, sigma_0_sq, kappa_0, nu_0 = 0.0, 1.0, 1.0, 1.0

        kappa_n = kappa_0 + n
        nu_n = nu_0 + n
        mu_n = (kappa_0 * mu_0 + n * x_bar) / kappa_n
        sigma_n_sq = (nu_0 * sigma_0_sq + (n - 1) * s_sq +
                      (kappa_0 * n / kappa_n) * (x_bar - mu_0)**2) / nu_n

        # Marginal posterior on mu: t_{nu_n}(mu_n, sigma_n^2 / kappa_n).
        mean_unc = np.sqrt(sigma_n_sq / kappa_n * nu_n / (nu_n - 2.0))
        # Marginal posterior on sigma^2: Inv-Chi2(nu_n, sigma_n^2); delta method
        # on sqrt gives Var[sigma] ~ sigma_n^2 / (2 nu_n).
        stdev = float(np.sqrt(sigma_n_sq))
        stdev_unc = float(np.sqrt(sigma_n_sq / (2.0 * nu_n)))

        return {
            "rot_over_disp": rot_over_disp,
            "rot_over_disp_mean": float(mu_n),
            "rot_over_disp_mean_uncertainty": float(mean_unc),
            "rot_over_disp_stdev": stdev,
            "rot_over_disp_stdev_uncertainty": stdev_unc,
        }

    def _plot_rotation_diagnostic(self, rot_over_disp, mean, mean_unc, stdev,
                                  stdev_unc):
        fig, ax = plt.subplots(1, 1, figsize=(5, 4), constrained_layout=True)

        ax.hist(rot_over_disp, bins=200, histtype="step", color="k", lw=1.0)
        ax.axvline(mean, color="red", lw=2.0)

        ax.set_xlabel(r"$r_{\perp}\,\omega\,/\,\sigma_{\rm local}$",
                      fontsize=16)
        ax.set_ylabel(r"$N_{\mathrm{particles}}$", fontsize=16)
        ax.annotate(rf"$\mu = {mean:.4f} \pm {mean_unc:.4f}$",
                    xy=(0.7, 0.9),
                    xycoords="axes fraction",
                    fontsize=10)
        ax.annotate(rf"$\sigma = {stdev:.4f} \pm {stdev_unc:.4f}$",
                    xy=(0.65, 0.85),
                    xycoords="axes fraction",
                    fontsize=11)
        ax.legend(fontsize=10)

        fig.savefig(self.out_dir / "rotation_diagnostic.png",
                    dpi=500,
                    bbox_inches="tight")
        plt.close(fig)

    def save_realization(self, seed):
        if self.verbose:
            print(f"  -> Writing output to {self.out_dir}/")

        pd.DataFrame([{
            "n_particles": self.n,
            "psi_central": self.psi_central,
            "zeta": self.zeta,
            "zeta_crit": self.zeta_crit,
            "host": self.host_name,
            "nu": self.nu,
            "dlnm_dlnr": self.tidal["dlnm_dlnr"],
            "nu_eff": self.nu_eff,
            "r_gal_kpc": self.r_gal_kpc,
            "m_gc_msun": self.m_gc_msun,
            "rho_0_msun_pc3": self.rho_0_msun_pc3,
            "seed": seed,
        }]).to_csv(self.out_dir / "parameters.csv", index=False)

        pd.DataFrame([self.phys]).to_csv(self.out_dir / "physical_units.csv",
                                         index=False)

        # Kept out of physical_units.csv on purpose: that file describes the
        # model and is identical across seeds (collate_ics_table.py checks
        # this), while these numbers belong to one realisation.  Full precision,
        # so the factors undo the change of units to rounding.
        pd.DataFrame([{"seed": seed, **self.henon}]).to_csv(
            self.out_dir / "henon_units.csv", index=False,
            float_format="%.17g")

        df_particles = pd.DataFrame({
            "id": np.arange(1, self.n + 1),
            "k": 0.0,
            "m": 1.0 / self.n,
            "Reff": 0.0,
            "x": self.pos[:, 0],
            "y": self.pos[:, 1],
            "z": self.pos[:, 2],
            "vx": self.vel[:, 0],
            "vy": self.vel[:, 1],
            "vz": self.vel[:, 2],
            "id2": 0.0,
            "k2": 0.0,
            "m2": 0.0,
            "Reff2": 0.0,
            "a": 0.0,
            "e": 0.0,
        })

        np.savetxt(
            self.out_dir / "particles.csv",
            df_particles.values,
            delimiter=", ",
            fmt="%.12f",
        )

        # Escape diagnostics, deliberately a separate file: particles.csv is
        # read by KRIOS and its column layout is fixed, so nothing may be added
        # to it.  Coordinates here are the same Henon-unit values in the same
        # row order, so "id" joins the two files and a row-order bug shows up as
        # a coordinate mismatch rather than silently misattributing energies.
        # henon_units.csv holds the factors that take those coordinates back to
        # pc and km/s; the energy columns are physical and were computed before
        # the change of units, so they do not depend on its normalisation.
        # The two files round differently -- "%.12f" there against "%.12g" here
        # -- so a correct join agrees to ~5e-12 rather than bit-for-bit; a real
        # mismatch is O(1) and cannot be confused with that.
        # See _jacobi_energies for what the three energy columns mean.
        pd.DataFrame({
            "id": df_particles["id"],
            "x": self.pos[:, 0],
            "y": self.pos[:, 1],
            "z": self.pos[:, 2],
            "vx": self.vel[:, 0],
            "vy": self.vel[:, 1],
            "vz": self.vel[:, 2],
            "E_J_kms2": self.energies["E_J_kms2"],
            "E_tilde": self.energies["E_tilde"],
        }).to_csv(self.out_dir / "particle_energies.csv",
                  index=False,
                  float_format="%.12g")


def report_envelope_violations(model_dir, violations):
    """Catalogue density-envelope violations for one set of realisations.

    ``violations`` maps seed -> largest rho/rho_max met while sampling that
    realisation (see :meth:`TiroInitialConditionSampler._sample_positions`).
    If any exceeded 1 they are written to ``sampling_warnings.csv`` in
    ``model_dir`` and a single warning is issued for the set; the realisations
    themselves are kept.  No file means the envelope held for every seed.
    Returns the catalogue path, or None.
    """
    bad = {seed: worst for seed, worst in violations.items() if worst > 1.0}
    if not bad:
        return None
    path = Path(model_dir) / "sampling_warnings.csv"
    pd.DataFrame({
        "seed": list(bad),
        "warning": "density_envelope_violated",
        "max_rho_over_rho_max": list(bad.values()),
    }).to_csv(path, index=False)
    listing = ", ".join(f"seed {seed}: {worst:.2f}"
                        for seed, worst in bad.items())
    warnings.warn(
        f"density envelope violated in {len(bad)} of {len(violations)} "
        f"realisation(s) of {Path(model_dir).name} (largest rho/rho_max -- "
        f"{listing}).  Proposals above the envelope were accepted "
        f"unconditionally, so those regions are under-sampled in the "
        f"realisations listed.  Catalogued in {path}; raise "
        f"_SHELL_ENVELOPE_SAFETY, _SHELL_ANGLE_SAMPLES or the shell count in "
        f"_prepare_shells to remove it.",
        RuntimeWarning,
        stacklevel=2)
    return path


def main():
    parser = argparse.ArgumentParser(
        description="TIRO IC generator -- Arditi & Varri (2025)")
    parser.add_argument("N", type=int, help="Number of particles")
    parser.add_argument("--psi", type=float, default=_DEFAULT_PSI)
    zeta_group = parser.add_mutually_exclusive_group()
    zeta_group.add_argument("--zeta",
                            type=float,
                            default=None,
                            help="Degree of asynchronism, zeta = "
                            "omega^2/Omega^2 - 1. 0 is synchronous rotation, "
                            f"-1 is non-rotating (default {_DEFAULT_ZETA:g}). "
                            "Must be >= -1 and below zeta_crit, or the model "
                            "is unbound; --allow_supercritical overrides.")
    zeta_group.add_argument(
        "--zeta_max",
        action="store_true",
        help="Solve for zeta_crit at this (psi, epsilon, "
        "nu) and use zeta = zeta_safety * zeta_crit -- the "
        "fastest spin whose Jacobi surface is still "
        "closed.")
    parser.add_argument(
        "--zeta_safety",
        type=float,
        default=_ZETA_SAFETY,
        help="Fraction of zeta_crit used by --zeta_max "
        f"(default {_ZETA_SAFETY}). 1.0 sits exactly on the "
        "critical curve, where the closed-surface check cannot "
        "succeed.")
    parser.add_argument("--allow_supercritical",
                        action="store_true",
                        help="Skip the zeta_crit check and downgrade the "
                        "open-Jacobi-surface error to a warning, sampling the "
                        "model anyway. Its particles will include genuinely "
                        "unbound stars at t = 0.")
    parser.add_argument(
        "--host",
        choices=["kepler", "mw2022_sph"],
        default=_DEFAULT_HOST,
        help="Host galactic potential: 'kepler' (point mass, "
        "nu = 3) or 'mw2022_sph' (the spherical components of "
        "MilkyWayPotential2022 -- NFW halo, Hernquist bulge "
        "and nucleus; nu and Omega^2 evaluated at r_gal). nu = "
        "3 - dlnM/dlnR sets the tidal radius, r_J^3 = R^3 "
        "M_GC/(nu M(<R)), and is 1.6-1.9 for mw2022_sph over "
        "3-20 kpc against 3 for a point mass.")
    parser.add_argument(
        "--M_GC",
        type=float,
        default=_DEFAULT_M_GC,
        help="Total cluster mass in Msun (default "
        f"{_DEFAULT_M_GC:g}). With --rho_0 it sets the King radius, "
        "r_0^3 = M_GC/(rho_norm M_hat). It leaves epsilon, and so the "
        "dimensionless model and zeta_crit, untouched, but rescales "
        "r_hm and sigma as M_GC^(1/3) and moves the E_J/E_tilde escape "
        "diagnostics through the cluster-host mass ratio.")
    parser.add_argument("--rho_0", type=float, default=_DEFAULT_RHO_0)
    parser.add_argument("--r_gal", type=float, default=_DEFAULT_R_GAL)
    parser.add_argument("--n_real", type=int, default=1)
    parser.add_argument("-q", "--quiet", action="store_false", dest="verbose")

    args = parser.parse_args()

    if args.verbose:
        print("\n=== TIRO IC Generator (Arditi & Varri 2025) ===\n")

    sampler = TiroInitialConditionSampler(
        n_particles=args.N,
        psi_central=args.psi,
        zeta=args.zeta,
        zeta_max=args.zeta_max,
        zeta_safety=args.zeta_safety,
        allow_supercritical=args.allow_supercritical,
        host=args.host,
        m_gc_msun=args.M_GC,
        rho_0_msun_pc3=args.rho_0,
        r_gal_kpc=args.r_gal,
        verbose=args.verbose,
    )

    envelope_violations = {}
    for i in range(args.n_real):
        seed = 42 + i * 100
        sampler.generate_realization(seed)
        envelope_violations[seed] = sampler.envelope_violation

        lz = (sampler.pos[:, 0] * sampler.vel[:, 1] -
              sampler.pos[:, 1] * sampler.vel[:, 0])

        if args.verbose:
            k = sampler.kinematics
            print(f"  Diagnostics (seed={seed}):")
            print(f"    mean_Lz/particle              = {np.mean(lz):.4e}  "
                  "(Henon units)")
            print(f"    omega                         = {sampler.omega:.4f}")
            print(f"    <v_rot/sigma>                 = "
                  f"{k['rot_over_disp_mean']:+.4f} +/- "
                  f"{k['rot_over_disp_mean_uncertainty']:.4f}")
            print(f"    stdev(v_rot/sigma)            =  "
                  f"{k['rot_over_disp_stdev']:.4f} +/- "
                  f"{k['rot_over_disp_stdev_uncertainty']:.4f}")

        sampler.save_realization(seed)

    # One message for the whole set, after every realisation is written.
    report_envelope_violations(sampler.out_dir.parent, envelope_violations)

    if args.verbose:
        print("\nDone.")


if __name__ == "__main__":
    main()
