#!/usr/bin/env bash
# ============================================================================
# 02.run_ricker_shots.sh — signature shot with Ricker sources
#
# The two 1-m runs of the signature shot (event 2) that the deconvolution of
# the empirical source needs (03.stf_deconvolution.py):
#
#   2_ricker20   Ricker 20 Hz (SConstruct default FREQ)
#   2_f0fit      Ricker FREQ=10.05 (peak frequency fitted by
#                01.fit_wavelet.py, wavelet_fit.json)
#
# All: EVENT=2, 1-m model, dt=1e-4, nt=10001 (SConstruct defaults).
# ~2-4 h each with 12 threads. RESUMABLE (skips runs with rec_model ready).
# Shipped in the results pack (4.Elastic_Simulations/RESULTS/).
# ============================================================================
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
SIM="$REPO/4.Elastic_Simulations"
MODELS="$REPO/2.Build_Models/RESULTS"
W="$REPO/0.Environment/run_madagascar.sh"
RUNS="$SIM/RESULTS/signature_variants"

mkdir -p "$RUNS"
cp "$REPO/1.Data/RESULTS/events.json" "$RUNS/events.json"

# name|extra scons arguments
SPECS=(
    "2_ricker20|"
    "2_f0fit|FREQ=10.05"
)

for spec in "${SPECS[@]}"; do
    IFS='|' read -r name extra <<< "$spec"
    d="$RUNS/$name"
    if [ -s "$d/RSFDATA/rec_model.rsf@" ] || [ -s "$d/rec_model.rsf@" ]; then
        echo "== $name: ready — skipping"
        continue
    fi
    mkdir -p "$d"
    case "$extra" in *MODELDIR=*) mdir="" ;; *) mdir="MODELDIR=$MODELS/Model3D" ;; esac
    echo "== $name: start $(date '+%T')"
    RUN_DIR="$d" "$W" "scons -f $SIM/SConstruct EVENT=2 $extra $mdir rec_model.rsf > run_scons.log 2>&1" \
        || { echo "** $name FAILED (see $d/run_scons.log) **"; exit 1; }
    RUN_DIR="$d" "$W" "python3 $SIM/check_stability.py rec_model.rsf" \
        || echo "** $name: UNSTABLE (recorded) **"
done
echo "Ricker shots complete."
