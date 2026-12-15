#!/usr/bin/env bash
# ============================================================================
# 02.run_signature_variants.sh — source and model variants of the signature shot
#
# Six 1-m runs of the signature shot (event 2) read by
# 5.Elastic_Analysis/ (comparison with the field and sensitivity):
#
#   2_vs090    FREQ=10.05 VSSCALE=0.90   (Vs -10 %)
#   2_vs110    FREQ=10.05 VSSCALE=1.10   (Vs +10 %)
#   2_iso      FREQ=10.05 ISO=y          (isotropic source)
#   2_stf      WAV=wav_stf.rsf           (empirical source, written by
#                                         3.Source_STF/03.stf_deconvolution.py)
#   2_berlage  WAV=wav_berlage.rsf       (Berlage fit, same script)
#   2_stoch    MODELDIR=Model3D_stoch    (von Karman realization, see
#                                         2.Build_Models/04.make_stochastic_model.py)
#
# The Ricker shots of the same event are in
# 3.Source_STF/02.run_ricker_shots.sh.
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
    RUN_DIR="$d" "$W" "scons -f $SIM/SConstruct EVENT=2 $extra $mdir rec_model.rsf > run_scons.log 2>&1" \
        || { echo "** $name FAILED (see $d/run_scons.log) **"; exit 1; }
    RUN_DIR="$d" "$W" "python3 $SIM/check_stability.py rec_model.rsf" \
        || echo "** $name: UNSTABLE (recorded) **"
done
echo "Signature-shot variants complete."
