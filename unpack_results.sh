#!/usr/bin/env bash
# ============================================================================
# unpack_results.sh — verifies and unpacks results_pack.tar.gz into the repo
#
# results_pack.tar.gz is distributed as a GitHub Release asset (it holds the
# simulation results that are too heavy for git: the 85 multi-resolution
# runs, the 8 signature-shot variant runs, the viscoelastic stage-3 run
# outputs and the 2.5-D section data — ~430 MB). Download it next to this
# script (or pass its path) and run:
#
#   ./unpack_results.sh [path/to/results_pack.tar.gz]
#
# Contents are extracted into:
#   4.Simulations/RESULTS/multires/            (85 runs)
#   4.Simulations/RESULTS/signature_variants/  (8 signature-shot variants)
#   6.Viscoelastic_Analysis/RESULTS/stage3/runs/  (107 run directories)
#   6.Viscoelastic_Analysis/RESULTS/stage2/section_F8[_dx05]/
# ============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PACK="${1:-$HERE/results_pack.tar.gz}"
[ -f "$PACK" ] || { echo "results_pack.tar.gz not found — download it from the GitHub Release and run: ./unpack_results.sh [path]"; exit 1; }

echo "verifying checksum..."
( cd "$(dirname "$PACK")" && sha256sum -c "$HERE/SHA256SUMS" )

echo "unpacking into $HERE ..."
tar -xzf "$PACK" -C "$HERE"
echo "done. The analysis stages (5 and 6) can now run without re-simulating."
