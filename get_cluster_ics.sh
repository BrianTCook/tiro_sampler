#!/usr/bin/env bash
# Initial conditions for the cluster models of the paper: 8 models x 5 realisations.
#
#   2 progenitors  compact: M_GC = 2e5 Msun, rho_0 = 500 Msun/pc^3
#                  puffy:   M_GC = 5e4 Msun, rho_0 =  80 Msun/pc^3
#   x 2 radii      r_gal = 3 and 10 kpc in mw2022_sph
#   x 2 spins      the non-rotating control (zeta = -1) and --zeta_max (ZETA_SAFETY x zeta_crit)
#   x 5 seeds      42, 142, 242, 342, 442 (the generator's own sequence for --n_real 5)
#
# All psi = 3, N = 200000. At fixed rho_0 the mass does not touch the dimensionless model: it
# rescales r_0, r_hm and sigma as M_GC^(1/3) and moves the E_J/E_tilde escape diagnostics through the
# cluster-host mass ratio.
#
# The files are in Henon units under one change of units (G = M = 1, U_self = -1/2, velocity unit
# derived from the length unit), with the factors back to pc and km/s in each seed's
# henon_units.csv. See "Units of the generated files" in README.md.
#
# ZETA_SAFETY is the fraction of zeta_crit the spinning models are built at (the generator's
# --zeta_safety). zeta_crit is the root of "psi = 0 surface touches the L1 saddle", solved by
# bracketed root-finding, and the model stays well behaved all the way to it, so the fraction is a
# margin and not a numerical limit. 0.999 leaves the spin 0.02-0.05% below omega_crit and the
# boundary reaching 98-99% of r_L1 along the tidal axis. Exactly 1.0 is refused: the boundary star's
# E_J is zero to round-off and the closed-surface check cannot pass. Directory names carry zeta to
# one decimal only, so sets built at different ZETA_SAFETY can share a name: keep them in separate
# OUT_DIRs and read zeta from parameters.csv.
#
# Output goes to $OUT_DIR (default: dec14_tiro_ics_subdir next to this script), all eight models
# side by side, and nothing existing is overwritten: the script stops if $OUT_DIR already holds a
# model at these radii. get_ngc5466_ics.sh writes its pair into the same directory.
#
#   $OUT_DIR/tiro_ics_N200000_..._mgc2e+05_rho05e+02_rgal{3.0,10.0}/seed*/     compact
#   $OUT_DIR/tiro_ics_N200000_..._mgc5e+04_rho08e+01_rgal{3.0,10.0}/seed*/     puffy
#
# Usage (about 25 minutes on a 10-core laptop):
#
#   bash get_cluster_ics.sh
#   OUT_DIR=/path/to/ic_set PYTHON=/path/to/python bash get_cluster_ics.sh
#   N=5000 N_REAL=1 OUT_DIR=/tmp/smoke bash get_cluster_ics.sh     # quick smoke test
#
# The pair sums are numba-parallel; OMP/OpenBLAS are held to one thread unless set in the environment.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GENERATOR="${HERE}/generate_ics_for_spinning_clusters.py"
PYTHON="${PYTHON:-python}"
OUT_DIR="${OUT_DIR:-${HERE}/dec14_tiro_ics_subdir}"
N="${N:-200000}"
N_REAL="${N_REAL:-5}"
ZETA_SAFETY="${ZETA_SAFETY:-0.999}"
PSI=3
HOST=mw2022_sph
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

# name, M_GC [Msun], rho_0 [Msun/pc^3]
PROGENITORS=(
    "compact 2e5 500"
    "puffy 5e4 80"
)
R_GALS=(3 10)

for r_gal in "${R_GALS[@]}"; do
    if compgen -G "${OUT_DIR}/tiro_ics_*_rgal${r_gal}.0" >/dev/null; then
        echo "FATAL: ${OUT_DIR} already holds models at r_gal = ${r_gal} kpc; refusing to overwrite." >&2
        echo "       Set OUT_DIR to a new location." >&2
        exit 1
    fi
done
mkdir -p "$OUT_DIR"
cd "$OUT_DIR"   # the generator writes tiro_ics_*/ into the working directory

for prog in "${PROGENITORS[@]}"; do
    read -r name m_gc rho_0 <<<"$prog"
    for r_gal in "${R_GALS[@]}"; do
        common=("$N" --psi "$PSI" --host "$HOST" --M_GC "$m_gc" --rho_0 "$rho_0"
                --r_gal "$r_gal" --n_real "$N_REAL")
        echo "=== ${name}, r_gal = ${r_gal} kpc, control (zeta = -1) ==="
        "$PYTHON" "$GENERATOR" "${common[@]}" --zeta -1
        echo "=== ${name}, r_gal = ${r_gal} kpc, zeta = ${ZETA_SAFETY} zeta_crit ==="
        "$PYTHON" "$GENERATOR" "${common[@]}" --zeta_max --zeta_safety "$ZETA_SAFETY"
    done
done

# Every realisation must carry its change of units.
expected=$((${#PROGENITORS[@]} * ${#R_GALS[@]} * 2 * N_REAL))
found=$(find "$OUT_DIR" -path '*/tiro_ics_*_rgal[0-9]*.0/seed*/henon_units.csv' | wc -l | tr -d ' ')
if [ "$found" -ne "$expected" ]; then
    echo "FATAL: ${found} henon_units.csv under ${OUT_DIR}, expected ${expected}." >&2
    exit 1
fi
echo "Wrote ${found} realisations under ${OUT_DIR}"

# The generator catalogues sampling problems once per model instead of stopping; list any it left.
catalogues=$(find "$OUT_DIR" -path '*/tiro_ics_*/sampling_warnings.csv' | sort)
if [ -n "$catalogues" ]; then
    echo "WARNING: sampling problems were catalogued for these models:" >&2
    echo "$catalogues" >&2
fi

# A synchronously rotating model (zeta = 0), useful as a test case:
#   python generate_ics_for_spinning_clusters.py 200000 --psi 3 --rho_0 500 --host mw2022_sph --M_GC 5e4 --r_gal 10 --zeta 0
