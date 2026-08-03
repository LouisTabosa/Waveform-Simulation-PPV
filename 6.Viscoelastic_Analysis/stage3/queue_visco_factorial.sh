#!/usr/bin/env bash
# ============================================================================
# queue_visco_factorial.sh — stage 4: window factorial on the PHYSICS tier
#
# 6 configs x 4 anchors (short elastic gate vs rec_model from
# RESULTS/multires + full visco_vm1), mirroring the paper's
# 4.Simulations/run_multires.sh (same SConstruct/args; dt=1e-4, NT=15001,
# NB=30, identical STF). At the end, the OPTIONAL corner of the plan:
# F5 1 m elast_vm1 (~6 h).
# Resumable: prepare and run both skip if done. A failing config is
# RECORDED and the matrix continues (coarse instability is a result).
#
# Usage: bash 6.Viscoelastic_Analysis/stage3/queue_visco_factorial.sh
# ============================================================================
set -uo pipefail
PROJ="$(cd "$(dirname "$0")/../.." && pwd)"
W="$PROJ/0.Environment/run_madagascar.sh"
P="$PROJ/6.Viscoelastic_Analysis/stage3/prepare_event_3d.py"
R="$PROJ/6.Viscoelastic_Analysis/stage3/run_event_3d.py"
LOGDIR="$PROJ/6.Viscoelastic_Analysis/RESULTS/stage3/data"
LOG="$LOGDIR/factorial_queue.log"
mkdir -p "$LOGDIR"

EVENTS=(2023_F8 2 1911_F06 2023_F5)
CONFIGS=(L25dx25 L10dx10 L50dx50 L25dx10 L50dx10 D10)

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

t0=$(date +%s)
say "FACTORIAL QUEUE: ${#EVENTS[@]} events x ${#CONFIGS[@]} configs"
for ev in "${EVENTS[@]}"; do
    for cfg in "${CONFIGS[@]}"; do
        say "== $ev __ $cfg"
        if ! "$W" "python3 $P --event $ev --config $cfg" \
                >> "$LOG" 2>&1; then
            say "** $ev __ $cfg: PREPARE FAILED — matrix continues"
            continue
        fi
        if ! "$W" "python3 $R --event $ev --config $cfg --runs gate,visco_vm1" \
                >> "$LOG" 2>&1; then
            say "** $ev __ $cfg: RUN FAILED/gate — matrix continues"
        fi
    done
done
say "FACTORIAL COMPLETE in $(( ($(date +%s) - t0) / 60 )) min."

say "== optional corner: 2023_F5 1 m elast_vm1 (~6 h)"
if ! "$W" "python3 $R --event 2023_F5 --runs elast_vm1" \
        >> "$LOG" 2>&1; then
    say "** F5 elast_vm1 FAILED"
fi
say "QUEUE COMPLETE in $(( ($(date +%s) - t0) / 60 )) min."
