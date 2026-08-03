#!/usr/bin/env bash
# ============================================================================
# run_e2_variants.sh — signature-event (E2) source/model variant runs
#
# Reproduces the eight 1-m runs of the signature shot used by the source
# chain and the sensitivity analyses (recipes documented in
# 3.Source_STF/stf_deconvolution.py and 5.Elastic_Analysis/sens_analysis.py):
#
#   2_ricker20          Ricker 20 Hz (SConstruct default FREQ)
#   2_f0fit    Ricker FREQ=10.05 (fitted f0, wavelet_fit.json)
#   2_vs090    FREQ=10.05 VSSCALE=0.90   (sensitivity C4)
#   2_vs110    FREQ=10.05 VSSCALE=1.10   (sensitivity C4)
#   2_iso      FREQ=10.05 ISO=y          (isotropic source, C5)
#   2_stf      WAV=wav_stf.rsf           (empirical STF — run
#                                              3.Source_STF/stf_deconvolution.py first)
#   2_berlage  WAV=wav_berlage.rsf       (Berlage fit)
#   2_stoch    FREQ=10.05 MODELDIR=Model3D_stoch (von Karman realization —
#                                              run 2.Build_Models/make_stochastic_model.py first)
#
# All: EVENT=2, 1-m model, dt=1e-4, nt=10001 (SConstruct defaults).
# ~2-4 h each with 12 threads. RESUMABLE (skips runs with rec_model ready).
# ============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
MODELS="$REPO/2.Build_Models/RESULTS"
W="$REPO/0.Environment/run_madagascar.sh"
RUNS="$HERE/RESULTS/signature_variants"

mkdir -p "$RUNS"
cp "$REPO/1.Data/RESULTS/events.json" "$RUNS/events.json"

# name|extra scons arguments
SPECS=(
    "2_ricker20|"
    "2_f0fit|FREQ=10.05"
    "2_vs090|FREQ=10.05 VSSCALE=0.90"
    "2_vs110|FREQ=10.05 VSSCALE=1.10"
    "2_iso|FREQ=10.05 ISO=y"
    "2_stf|WAV=wav_stf.rsf"
    "2_berlage|WAV=wav_berlage.rsf"
    "2_stoch|FREQ=10.05 MODELDIR=$MODELS/Model3D_stoch"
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
    RUN_DIR="$d" "$W" "scons -f $HERE/SConstruct EVENT=2 $extra $mdir rec_model.rsf > run_scons.log 2>&1" \
        || { echo "** $name FAILED (see $d/run_scons.log) **"; exit 1; }
    RUN_DIR="$d" "$W" "python3 $HERE/check_stability.py rec_model.rsf" \
        || echo "** $name: UNSTABLE (recorded) **"
done
echo "E2 variant runs complete."
