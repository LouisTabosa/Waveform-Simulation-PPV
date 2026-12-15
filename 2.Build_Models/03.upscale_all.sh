#!/usr/bin/env bash
# ============================================================================
# 03.upscale_all.sh — builds every upscaled model used in the paper
#
# Reproduces the full content of 2.Build_Models/RESULTS/upscaled/:
#   9 fine crops x 5 configs (L10dx10, L25dx25, L50dx50, L25dx10, L50dx10)
#   + the Backus variant L25dx25_backus for the E2 crop (Model3D).
#
# Prerequisites: the fine 1-m crops built by 01.build_model123.py (Model3D) and
# 02.build_model_crop.py (Model3D_1911, Model3D_F1..F6, F8). Runs inside the
# container (numpy only). ~2 min per model on a desktop CPU.
# ============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
W="$HERE/../0.Environment/run_madagascar.sh"

MODELS=(Model3D Model3D_1911 Model3D_F1 Model3D_F2 Model3D_F3 Model3D_F4
        Model3D_F5 Model3D_F6 Model3D_F8)
COMBOS='10x10,25x25,50x50,25x10,50x10'

for M in "${MODELS[@]}"; do
    echo "== $M =="
    "$W" "python3 '$HERE/upscale_crop.py' --model $M --combos $COMBOS"
done

# Backus (harmonic) operator variant used by the operator A/B in the paper
echo "== Model3D (backus) =="
"$W" "python3 '$HERE/upscale_crop.py' --model Model3D --combos 25x25 --operator backus"

echo "done: $(ls -d "$HERE"/RESULTS/upscaled/*/L* | wc -l) upscaled model dirs"
