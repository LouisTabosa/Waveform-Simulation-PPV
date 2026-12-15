#!/usr/bin/env bash
# ============================================================================
# 13.run_all.sh — every 3-D viscoelastic-tier run of the article
#
# Usage: bash 7.Viscoelastic_Simulations/13.run_all.sh <block> [<block> ...]
#
#   base          14 events at 1 m, the 2 x 2 factorial of attenuation and
#                 free surface (three arms per event; the fourth is the
#                 elastic baseline of stage 4). ~4-9 h per arm, ~20 GB RAM.
#   factorial     14 events x 6 coarse configurations (minutes per run)
#   folds         14 events at 1 m with the calibration of each held-out
#                 fold: the main result of the article (43 runs, ~6 h each)
#   folds_coarse  the same in D10 and L25dx25 (86 runs, minutes each)
#   geology       interfaces shifted by -35, -10, +10 and +35 m, D10
#                 (56 runs, minutes each)
#   geometry      placement and source-bell control, 4 events
#
# The blocks need: the models (stage 2), the solver (0.Environment/02), the
# elastic runs of stage 4 (gates) and, for the folds, the base runs.
# Everything is resumable: complete runs are skipped, whether made here or
# unpacked from the results pack. The pack holds the receiver traces of all
# blocks, so none of this is needed to reproduce the analyses; to redo a run,
# move its folder out of RESULTS/runs/.
# ============================================================================
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
V="7.Viscoelastic_Simulations"
W="$REPO/0.Environment/run_madagascar.sh"
LOG="$REPO/$V/RESULTS/run_all.log"
mkdir -p "$REPO/$V/RESULTS/runs"

EVENTS=(2 1911_F05 1911_F06 1911_F07 1911_F08 1911_F09 1911_F10
        2023_F1 2023_F2 2023_F3 2023_F4 2023_F5 2023_F6 2023_F8)
CONFIGS=(L25dx25 L10dx10 L50dx50 L25dx10 L50dx10 D10)
GEO_EVENTS=(2 1911_F06 2023_F8 2023_F5)

model_of() {
    case "$1" in
        2)       echo Model3D ;;
        1911_*)  echo Model3D_1911 ;;
        2023_F*) echo "Model3D_F${1#2023_F}" ;;
    esac
}
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
py() {  # py <script> <arguments...>: a failure is recorded, the queue goes on
    local s="$1"; shift
    "$W" "python3 '$REPO/$V/$s' $*" >> "$LOG" 2>&1 \
        || { say "** FAILED: $s $*"; return 1; }
}

RUNS="$REPO/$V/RESULTS/runs"
packed() {  # packed <run> <trace> [<trace> ...]: unpacked from the results pack
    local run="$1" t; shift
    for t in "$@"; do [ -s "$RUNS/$run/dat_$t.rsf@" ] || return 1; done
    say "== $run: ready (results pack)"
}

base_model() {  # base_model <event> [<config>]: model of the base run, which
                # the variants reuse and the results pack does not carry
    local ev="$1" cfg="${2:-}"
    [ -e "$RUNS/$ev${cfg:+__$cfg}/den_final.rsf" ] && return 0
    if [ "$ev" = 2 ] && [ -z "$cfg" ]; then py 06.prepare_signature_shot.py
    else py 05.prepare_event_3d.py --event "$ev" ${cfg:+--config $cfg}; fi
}

base() {
    for ev in "${EVENTS[@]}"; do
        packed "$ev" visco_vm1 elast_vm1 visco_vm0 && continue
        say "== base $ev"
        if [ "$ev" = 2 ]; then
            py 06.prepare_signature_shot.py \
                && py 08.run_signature_shot.py \
                && py 07.run_event_3d.py --event 2 --runs visco_vm0
        else
            py 05.prepare_event_3d.py --event "$ev" \
                && py 07.run_event_3d.py --event "$ev" \
                      --runs gate,visco_vm1,elast_vm1,visco_vm0
        fi
    done
}

factorial() {
    for ev in "${EVENTS[@]}"; do for cfg in "${CONFIGS[@]}"; do
        packed "${ev}__$cfg" visco_vm1 && continue
        say "== factorial ${ev}__$cfg"
        py 05.prepare_event_3d.py --event "$ev" --config "$cfg" \
            && py 07.run_event_3d.py --event "$ev" --config "$cfg" \
                  --runs gate,visco_vm1
    done; done
}

one_fold() {  # one_fold <event> <fold> [<config>]
    local ev="$1" k="$2" cfg="${3:-}"
    local name="$ev${cfg:+__$cfg}__fold_$k"
    packed "$name" visco_vm1 && return 0
    say "== $name"
    base_model "$ev" "$cfg" || return 0
    py 09.prepare_fold.py --event "$ev" --fold "$k" ${cfg:+--config $cfg} \
        && py 07.run_event_3d.py --event "$ev" --run-name "$name" \
              --runs visco_vm1
}
folds() {  # folds [<config>]
    for ev in "${EVENTS[@]}"; do for k in sem_B sem_C sem_D; do
        one_fold "$ev" "$k" "${1:-}"
    done; done
    one_fold 2 BD "${1:-}"
}

geology() {
    for ev in "${EVENTS[@]}"; do
        local m; m="$(model_of "$ev")"
        for t in m35:-35 m10:-10 p10:+10 p35:+35; do
            local d="$REPO/2.Build_Models/RESULTS/shifted/${m}__dz${t%%:*}"
            local name="${ev}__D10__c5${t%%:*}"
            packed "$name" visco_vm1 && continue
            [ -d "$d" ] || py 10.shift_interfaces.py --fino "$m" "--dz=${t#*:}"
            say "== $name"
            py 05.prepare_event_3d.py --event "$ev" --config D10 \
                  --fine-dir "'$d'" --run-name "$name" \
                && py 07.run_event_3d.py --event "$ev" --run-name "$name" \
                      --runs visco_vm1
        done
    done
}

geometry() {
    for ev in "${GEO_EVENTS[@]}"; do
        say "== geometry $ev"
        for g in s0 s0b s12 s25; do
            case "$ev:$g" in 2:s12|1911_F06:s0b) continue ;; esac  # no such group
            packed "${ev}__geo_$g" elast_vm1 && continue
            base_model "$ev" || continue
            py 11.place_sources_fine.py --event "$ev" --grupo "$g" \
                && py 07.run_event_3d.py --event "$ev" \
                      --run-name "${ev}__geo_$g" --runs elast_vm1
        done
        if compgen -G "$RUNS/${ev}__L*__geo_*/dat_elast_vm1.rsf@" > /dev/null; then
            say "== geometry $ev, coarse grids: ready (results pack)"; continue
        fi
        py 12.place_sources_coarse.py --event "$ev" --roda
    done
}

[ $# -gt 0 ] || { sed -n '2,24p' "$0"; exit 1; }
for b in "$@"; do
    case "$b" in
        base|factorial|folds|geology|geometry) "$b" ;;
        folds_coarse) folds D10; folds L25dx25 ;;
        *) echo "unknown block: $b"; exit 1 ;;
    esac
done
say "done: $*"
