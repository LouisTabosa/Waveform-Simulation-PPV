#!/usr/bin/env bash
# ============================================================================
# 03.unpack_results.sh — verifies and unpacks the results pack
#
# results_pack.tar.gz is an asset of the GitHub Release v2.0. It holds the
# receiver traces of every simulation, which are too heavy for git. With it,
# every analysis runs without a single simulation. Download it to the root
# of the repository (or pass its path) and run:
#
#   bash 0.Environment/03.unpack_results.sh [path/to/results_pack.tar.gz]
#
# Contents:
#   4.Elastic_Simulations/RESULTS/multires/            85 elastic runs
#   4.Elastic_Simulations/RESULTS/signature_variants/  8 elastic runs
#   6.Solver_Verification/RESULTS/{runs,refs,refs_mzz}/ benchmarks
#   7.Viscoelastic_Simulations/RESULTS/runs/           3-D runs
#   9.Pilot_Studies/RESULTS/section_F8*/               2.5-D section
# ============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PACK="${1:-$ROOT/results_pack.tar.gz}"
[ -f "$PACK" ] || { echo "not found: $PACK (download results_pack.tar.gz from the GitHub Release v2.0)"; exit 1; }

echo "verifying checksum..."
want="$(awk '$2 ~ /results_pack.tar.gz$/ {print $1}' "$ROOT/SHA256SUMS")"
have="$(sha256sum "$PACK" | awk '{print $1}')"
[ "$want" = "$have" ] || { echo "checksum mismatch: $have (expected $want)"; exit 1; }

echo "unpacking into $ROOT ..."
tar -xzf "$PACK" -C "$ROOT"
echo "done: stages 5, 6, 8 and 9 can run without simulating."
