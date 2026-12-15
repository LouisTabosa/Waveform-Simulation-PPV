#!/usr/bin/env bash
# ============================================================================
# 02.compile_solvers.sh — compiles the viscoelastic solvers (~1 min)
#
# Runs inside the container; started from the host, it re-launches itself
# there. The image is not modified: the programs go to
# 6.Solver_Verification/bin/.
#
#   sfewefd3d_visco_vac   3-D, one SLS per cell, vacuum/topography, clamped
#                         or traction-free surface (vacmode); extends the
#                         elastic sfewefd3d_vac of the image. Every
#                         viscoelastic run of the article uses it.
#   sfewefd2d_visco_vac   the 2-D counterpart (pilot studies)
#   sfviscoe2drec         2-D velocity-stress (pilot studies)
#
# Usage: bash 0.Environment/02.compile_solvers.sh
# ============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
if [ -z "${RSFROOT:-}" ]; then
    exec "$HERE/run_madagascar.sh" "bash '$HERE/02.compile_solvers.sh'"
fi
SRC="$ROOT/6.Solver_Verification/src"
BIN="$ROOT/6.Solver_Verification/bin"
mkdir -p "$BIN"

gcc -O3 -fopenmp -I"$RSFROOT/include" \
    "$SRC/Mviscoe2drec.c" -o "$BIN/sfviscoe2drec" \
    -L"$RSFROOT/lib" -lrsf -ltirpc -lm
echo "ok: $BIN/sfviscoe2drec"

# 2-D viscoelastic (SLS L=1) + vacuum/topography, psava/ewefd
# (displacement) family — needs fdutil.c and rsf_su
gcc -O3 -fopenmp -I"$RSFROOT/include" \
    "$SRC/Mewefd2d_visco_vac.c" "$SRC/fdutil.c" \
    -o "$BIN/sfewefd2d_visco_vac" \
    -L"$RSFROOT/lib" -lsu -lrsf -ltirpc -lm
echo "ok: $BIN/sfewefd2d_visco_vac"

# 3-D viscoelastic (SLS L=1) + vacuum/topography + vacmode,
# based on the elastic solver Mewefd3d_vac
gcc -O3 -fopenmp -I"$RSFROOT/include" \
    "$SRC/Mewefd3d_visco_vac.c" "$SRC/fdutil.c" \
    -o "$BIN/sfewefd3d_visco_vac" \
    -L"$RSFROOT/lib" -lsu -lrsf -ltirpc -lm
echo "ok: $BIN/sfewefd3d_visco_vac"
