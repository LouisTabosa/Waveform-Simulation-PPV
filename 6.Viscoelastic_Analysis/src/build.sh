#!/usr/bin/env bash
# Compiles the ViscoElastic research solvers inside the madagascar:1.0
# container. Binaries land in 6.Viscoelastic_Analysis/bin/ (bind-mount
# of the project); the image is NOT modified. Usage:
#   0.Environment/run_madagascar.sh \
#     "bash 6.Viscoelastic_Analysis/src/build.sh"
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HERE/../bin"

# Stage 1: 2D viscoelastic velocity-stress (patched pyang)
gcc -O3 -fopenmp -I"$RSFROOT/include" \
    "$HERE/Mviscoe2drec.c" -o "$HERE/../bin/sfviscoe2drec" \
    -L"$RSFROOT/lib" -lrsf -ltirpc -lm
echo "ok: $HERE/../bin/sfviscoe2drec"

# Stage 2: 2D viscoelastic (SLS L=1) + vacuum/topography, psava/ewefd
# (displacement) family — needs fdutil.c and rsf_su
gcc -O3 -fopenmp -I"$RSFROOT/include" \
    "$HERE/Mewefd2d_visco_vac.c" "$HERE/fdutil.c" \
    -o "$HERE/../bin/sfewefd2d_visco_vac" \
    -L"$RSFROOT/lib" -lsu -lrsf -ltirpc -lm
echo "ok: $HERE/../bin/sfewefd2d_visco_vac"

# Stage 3: 3D viscoelastic (SLS L=1) + vacuum/topography + vacmode,
# based on the paper chain's Mewefd3d_vac
gcc -O3 -fopenmp -I"$RSFROOT/include" \
    "$HERE/Mewefd3d_visco_vac.c" "$HERE/fdutil.c" \
    -o "$HERE/../bin/sfewefd3d_visco_vac" \
    -L"$RSFROOT/lib" -lsu -lrsf -ltirpc -lm
echo "ok: $HERE/../bin/sfewefd3d_visco_vac"
