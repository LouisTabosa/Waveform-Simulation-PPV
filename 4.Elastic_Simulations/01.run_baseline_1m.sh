#!/usr/bin/env bash
# ============================================================================
# 01.run_baseline_1m.sh — elastic 1-m baseline of the 14 events
#
# 14 SEQUENTIAL simulations, smooth 1-m model, empirical STF,
# dt=100 us, 1.5 s (NT=15001), JSNAP=5000:
#     2 (anchor) -> 1911_F05..F10 -> F4, F8, F5, F6, F1, F2, F3
# Estimated total: ~73 h (20 threads). RESUMABLE: runs whose result was
# already collected are skipped — you can interrupt and run again.
#
# Usage:   bash 4.Elastic_Simulations/01.run_baseline_1m.sh   (THREADS=16 bash ... to change)
#
# Per run:
#   1. copies the wavelet into the run dir and runs scons (own log);
#   2. checks stability (NaN/late growth) — ABORTS the batch on failure;
#   3. collects rec_model + geometry + sim_time + stability + log tail
#      into RESULTS/baseline_1m/<run>/ and re-packs results_1m.tar.gz
#      (incremental — can be transferred at any moment);
#   4. CLEANS the heavy model intermediates (keeps rec and wfl):
#      without this the batch would need >200 GB; with it, ~65 GB.
# ============================================================================
set -euo pipefail

SIM="$(cd "$(dirname "$0")" && pwd)"
KIT="$SIM/batch_1m"
REPO="$(cd "$SIM/.." && pwd)"
IMG=madagascar:1.0
THREADS="${THREADS:-20}"

mad() {  # mad <workdir> <command>
    docker run --rm \
        --user "$(id -u):$(id -g)" \
        -v "$REPO:$REPO" \
        -w "$1" \
        -e OMP_NUM_THREADS="$THREADS" \
        --cpus="$THREADS" \
        "$IMG" bash -c "source /opt/madagascar/share/madagascar/etc/env.sh && $2"
}

# run name|EVENT key|model directory (under 2.Build_Models)
RUNS=(
    "2|2|Model3D"
    "1911_F05|1911_F05|Model3D_1911"
    "1911_F06|1911_F06|Model3D_1911"
    "1911_F07|1911_F07|Model3D_1911"
    "1911_F08|1911_F08|Model3D_1911"
    "1911_F09|1911_F09|Model3D_1911"
    "1911_F10|1911_F10|Model3D_1911"
    "2023_F4|2023_F4|Model3D_F4"
    "2023_F8|2023_F8|Model3D_F8"
    "2023_F5|2023_F5|Model3D_F5"
    "2023_F6|2023_F6|Model3D_F6"
    "2023_F1|2023_F1|Model3D_F1"
    "2023_F2|2023_F2|Model3D_F2"
    "2023_F3|2023_F3|Model3D_F3"
)

OUTD="$REPO/4.Elastic_Simulations/RESULTS/baseline_1m"
mkdir -p "$OUTD" "$KIT/runs"
cp "$REPO/1.Data/RESULTS/events.json" "$KIT/runs/events.json"

for spec in "${RUNS[@]}"; do
    IFS='|' read -r name ev mdir <<< "$spec"

    if [ -s "$OUTD/$name/rec_model.rsf@" ]; then
        echo "==== $name: already collected — skipping ===="
        continue
    fi

    avail=$(df -BG --output=avail "$KIT" | tail -1 | tr -dc '0-9')
    if [ "$avail" -lt 10 ]; then
        echo "**** CRITICAL DISK (${avail} GB free) — ABORTING. Back up/clean and run again. ****"
        exit 1
    elif [ "$avail" -lt 30 ]; then
        echo "**** WARNING: only ${avail} GB free — plan a backup soon ****"
    fi

    d="$KIT/runs/$name"
    mkdir -p "$d"
    cp "$REPO/3.Source_STF/RESULTS/wav_stf_nt15001.rsf" \
       "$REPO/3.Source_STF/RESULTS/wav_stf_nt15001.rsf@" "$d/"

    echo "==== $name: start $(date '+%F %T') (log: batch_1m/runs/$name/run_scons.log) ===="
    mad "$d" "scons -f ../../SConstruct EVENT=$ev WAV=wav_stf_nt15001.rsf DT=0.0001 NT=15001 JSNAP=5000 MODELDIR=$REPO/2.Build_Models/RESULTS/$mdir rec_model.rsf wfl_model.rsf > run_scons.log 2>&1"
    echo "     end $(date '+%F %T'): $(cat "$d/sim_time.json" 2>/dev/null | tr -d '\n ')"

    if ! mad "$d" "python3 $KIT/check_stability.py rec_model.rsf"; then
        echo "**** INSTABILITY DETECTED in $name — BATCH ABORTED ****"
        echo "**** Check runs/$name/stability.json and the log.    ****"
        exit 1
    fi

    mkdir -p "$OUTD/$name"
    hdr="$d/rec_model.rsf"
    bin="$(grep -o 'in="[^"]*"' "$hdr" | tail -1 | sed 's/in="//;s/"$//')"
    [ -f "$bin" ] || bin="$d/$bin"
    cp "$hdr" "$OUTD/$name/rec_model.rsf"
    cp "$bin" "$OUTD/$name/rec_model.rsf@"
    sed -i 's|in="[^"]*"|in="rec_model.rsf@"|' "$OUTD/$name/rec_model.rsf"
    cp "$d/geometry_effective.json" "$d/sim_time.json" \
       "$d/stability.json" "$OUTD/$name/" 2>/dev/null || true
    tail -c 3000 "$d/run_scons.log" > "$OUTD/$name/log_tail.txt"

    # clean intermediates (keeps rec and wfl — fits on disk)
    find "$d/RSFDATA" -type f ! -name 'rec_model.rsf*' \
         ! -name 'wfl_model.rsf*' -delete 2>/dev/null || true

    tar -czf "$KIT/results_1m.tar.gz" \
        -C "$REPO/4.Elastic_Simulations/RESULTS" baseline_1m
    echo "     collected; results_1m.tar.gz refreshed ($(du -h "$KIT/results_1m.tar.gz" | cut -f1))"
done

echo ""
echo "======================================================================"
echo "BATCH COMPLETE. Collected results are in:"
echo "  $OUTD  (+ $KIT/results_1m.tar.gz)"
echo "The wavefield snapshots (wfl_model) stay in runs/*/RSFDATA — optional backup."
echo "======================================================================"
