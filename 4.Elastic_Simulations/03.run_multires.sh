#!/usr/bin/env bash
# ============================================================================
# 03.run_multires.sh — multi-resolution matrix of the single-hole batch
#
# 14 events x 6 configs + 1 Backus A/B = 85 runs (minutes each):
#   COUPLED : L10dx10, L25dx25, L50dx50   (window = grid)
#   FIXGRID : L25dx10, L50dx10            (fixed 10-m grid — separates
#                                          smoothing from dispersion)
#   D10     : RES=10 on the 1-m crop      (naive decimation, control)
#   BACKUS  : event 2 L25dx25_backus (operator A/B)
#
# Rules: NB=30 CELLS always (a short sponge is UNSTABLE); dt=100 us and
# NT=15001 uniform; STF identical to the 1-m batch; PLACE=rock on the
# upscaled models (not on D10). Stability check after EACH
# run (recorded, does not abort the matrix — instability in a coarse
# config is a RESULT, not an accident).
# RESUMABLE: skips the runs that are ready (made here or unpacked from the
# results pack). To redo one, move its folder out of RESULTS/multires/.
#
# Usage: bash 4.Elastic_Simulations/03.run_multires.sh   (~4 h with 12 threads)
#        bash 4.Elastic_Simulations/03.run_multires.sh 2023_F8 L50dx50  (one run)
# ============================================================================
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
MODELS="$REPO/2.Build_Models/RESULTS"
LOTE="$HERE/RESULTS/multires"
W="$REPO/0.Environment/run_madagascar.sh"
SC="$HERE/SConstruct"

mkdir -p "$LOTE"
cp "$REPO/1.Data/RESULTS/events.json" "$LOTE/events.json"

EVENTS=(2 1911_F05 1911_F06 1911_F07 1911_F08 1911_F09 1911_F10 \
        2023_F1 2023_F2 2023_F3 2023_F4 2023_F5 2023_F6 2023_F8)
CONFIGS=(L10dx10 L25dx25 L50dx50 L25dx10 L50dx10 D10)

model_of() {
    case "$1" in
        2)       echo Model3D ;;
        1911_*)  echo Model3D_1911 ;;
        2023_F*) echo "Model3D_F${1#2023_F}" ;;
    esac
}

run_one() {  # run_one <event> <config>
    local ev="$1" cfg="$2"
    local name="${ev}__${cfg}"
    local d="$LOTE/$name"
    local fine; fine=$(model_of "$ev")
    if [ -s "$d/stability.json" ] && { [ -s "$d/RSFDATA/rec_model.rsf@" ] \
            || [ -s "$d/rec_model.rsf@" ]; }; then
        echo "== $name: ready — skipping"
        return 0
    fi
    mkdir -p "$d"
    cp "$REPO/3.Source_STF/RESULTS/wav_stf_nt15001.rsf" \
       "$REPO/3.Source_STF/RESULTS/wav_stf_nt15001.rsf@" "$d/"
    local extra
    if [ "$cfg" = "D10" ]; then
        extra="MODELDIR=$MODELS/$fine RES=10"
    else
        extra="MODELDIR=$MODELS/upscaled/$fine/$cfg PLACE=rock"
    fi
    echo "== $name: start $(date '+%T')"
    if ! RUN_DIR="$d" "$W" "scons -f $SC EVENT=$ev $extra NB=30 WAV=wav_stf_nt15001.rsf DT=0.0001 NT=15001 JSNAP=5000 rec_model.rsf wfl_model.rsf > run_scons.log 2>&1"; then
        echo "** $name: SCONS FAILED (see $d/run_scons.log) **"
        tail -5 "$d/run_scons.log" || true
        return 0    # continue the matrix; failure is recorded by absence
    fi
    RUN_DIR="$d" "$W" "python3 $HERE/check_stability.py rec_model.rsf" \
        || echo "** $name: UNSTABLE (recorded in stability.json) **"
    echo "   end $(date '+%T'): $(tr -d '\n ' < "$d/sim_time.json" 2>/dev/null)"
}

if [ $# -eq 2 ]; then run_one "$1" "$2"; exit; fi
[ $# -eq 0 ] || { echo "usage: $0 [<event> <configuration>]"; exit 1; }

t0=$(date +%s)
for ev in "${EVENTS[@]}"; do
    for cfg in "${CONFIGS[@]}"; do
        run_one "$ev" "$cfg"
    done
done
run_one 2 L25dx25_backus

echo ""
echo "MATRIX COMPLETE in $(( ($(date +%s) - t0) / 60 )) min."
echo "Stability summary:"
for f in "$LOTE"/*/stability.json; do
    ok=$(python3 - "$f" <<'PYEOF'
import json,sys
print('OK ' if json.load(open(sys.argv[1]))['ok'] else 'BAD')
PYEOF
)
    echo "  $ok $(basename "$(dirname "$f")")"
done | sort
