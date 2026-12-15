#!/usr/bin/env bash
# ============================================================================
# 01.build_container.sh — builds the image madagascar:1.0 (~1-2 h, once)
#
# The Madagascar source is pinned to the commit of the image used for every
# published run (MADAGASCAR_COMMIT in docker/Dockerfile).
#
# Usage: bash 0.Environment/01.build_container.sh
# ============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

docker build \
    --build-arg USERNAME="$(id -un)" \
    --build-arg UID="$(id -u)" \
    --build-arg GID="$(id -g)" \
    -t madagascar:1.0 "$HERE/docker/"
