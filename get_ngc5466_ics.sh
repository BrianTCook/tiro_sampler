#!/usr/bin/env bash
# Initial conditions for the NGC 5466 models of the paper: a non-spinning control (zeta = -1) and a
# maximally spinning model (--zeta_max, ZETA_SAFETY x zeta_crit), N = 200000, five realisations each
# (seeds 42, 142, 242, 342, 442; N_REAL changes the count). See NGC5466_N2E5_ICS.md for how the
# parameters below were chosen.
#
# --host mw2022_sph sets only the two numbers TIRO takes from a host, the circular frequency Omega
# and the tidal anisotropy nu at --r_gal, which is why the sampler needs a spherical host. The N-body
# runs themselves orbit in the full MilkyWayPotential2022, disk included, on NGC 5466's own
# eccentric, inclined orbit. r_gal is therefore not where the cluster sits: it is the radius whose
# circular frequency in the spherical part equals the orbit-averaged <Omega_c^2>^1/2 of the real
# orbit over the radial period containing t = -5 Gyr. nu at that radius (1.83) is 11% below the
# orbit's effective value, a mismatch the generator cannot take.
#
# M_GC is 1.05 x the catalogue's present-day 5.61e4 Msun, and rho_0 makes the psi = 3 control's r_hm
# equal 1.05 x the present-day 13.75 pc = 14.44 pc.
#
# The files are in Henon units under one change of units (G = M = 1, U_self = -1/2, velocity unit
# derived from the length unit), with the factors back to pc and km/s in each seed's henon_units.csv;
# see "Units of the generated files" in README.md. ZETA_SAFETY is the fraction of zeta_crit the
# spinning model is built at; see get_cluster_ics.sh.
#
# Output goes to $OUT_DIR (default: dec14_tiro_ics_subdir next to this script, shared with
# get_cluster_ics.sh) and nothing existing is overwritten: the script stops if $OUT_DIR already
# holds a model at this r_gal.
#
#   $OUT_DIR/tiro_ics_N200000_psi3.0_zeta-1.0_hostmw2022_sph_nu1.833_mgc5.89e+04_rho08e+00_rgal19.0897/seed*/
#   $OUT_DIR/tiro_ics_N200000_psi3.0_zeta4.0_hostmw2022_sph_nu1.833_mgc5.89e+04_rho08e+00_rgal19.0897/seed*/
#
# Usage (about 8 minutes on a 10-core laptop):
#
#   bash get_ngc5466_ics.sh
#   OUT_DIR=/path/to/ic_set PYTHON=/path/to/python bash get_ngc5466_ics.sh

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GENERATOR="${HERE}/generate_ics_for_spinning_clusters.py"
PYTHON="${PYTHON:-python}"
OUT_DIR="${OUT_DIR:-${HERE}/dec14_tiro_ics_subdir}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

N="${N:-200000}"
N_REAL="${N_REAL:-5}"
ZETA_SAFETY="${ZETA_SAFETY:-0.999}"
PSI=3
R_GAL=19.0897   # catalogue orbit (Vasiliev & Baumgardt 2021 coordinates)
M_GC=5.89e+04
RHO_0=7.518

if compgen -G "${OUT_DIR}/tiro_ics_*_rgal${R_GAL}" >/dev/null; then
    echo "FATAL: ${OUT_DIR} already holds models at r_gal = ${R_GAL} kpc; refusing to overwrite." >&2
    echo "       Set OUT_DIR to a new location." >&2
    exit 1
fi
mkdir -p "$OUT_DIR"
cd "$OUT_DIR"   # the generator writes tiro_ics_*/ into the working directory

common=("$N" --psi "$PSI" --host mw2022_sph --r_gal "$R_GAL" --M_GC "$M_GC" --rho_0 "$RHO_0" --n_real "$N_REAL")
"$PYTHON" "$GENERATOR" "${common[@]}" --zeta -1
"$PYTHON" "$GENERATOR" "${common[@]}" --zeta_max --zeta_safety "$ZETA_SAFETY"

# Every realisation must carry its change of units.
found=$(find "$OUT_DIR" -path "*/tiro_ics_*_rgal${R_GAL}/seed*/henon_units.csv" | wc -l | tr -d ' ')
expected=$((2 * N_REAL))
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
