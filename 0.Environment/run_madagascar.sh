#!/usr/bin/env bash
# ============================================================================
# Wrapper to run commands inside the madagascar:1.0 Docker image
#
# Usage:
#   run_madagascar.sh [--pip-openpyxl] "shell command"
#   run_madagascar.sh                  # interactive shell
#
# Optional environment variables:
#   THREADS  - OMP_NUM_THREADS inside the container (default: 12)
#   CPUS     - docker --cpus limit (default: 12)
#   RUN_DIR  - working directory inside the container (default: repo root)
#
# The repository is mounted at the SAME path as on the host, so that RSF
# headers with absolute paths (in="...") written during a run are valid
# both inside and outside the container. The repo root is derived from
# this script's location, so the clone can live anywhere.
# ============================================================================
set -euo pipefail

IMG=madagascar:1.0
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
THREADS="${THREADS:-12}"
CPUS="${CPUS:-12}"

PIP_PRELUDE=""
if [ "${1:-}" = "--pip-openpyxl" ]; then
    # --target avoids depending on $HOME (which does not exist in the container)
    PIP_PRELUDE='pip install --break-system-packages --quiet --target=/tmp/pipextra openpyxl >/dev/null 2>&1 && export PYTHONPATH=/tmp/pipextra:${PYTHONPATH:-} && '
    shift
fi

TTY_FLAGS=""
if [ -t 0 ] && [ -t 1 ]; then
    TTY_FLAGS="-it"
fi

CMD="${1:-bash}"

exec docker run --rm ${TTY_FLAGS} \
    --user "$(id -u):$(id -g)" \
    -v "${PROJ}:${PROJ}" \
    -w "${RUN_DIR:-${PROJ}}" \
    -e OMP_NUM_THREADS="${THREADS}" \
    --cpus="${CPUS}" \
    "${IMG}" \
    bash -c "source /opt/madagascar/share/madagascar/etc/env.sh && ${PIP_PRELUDE}${CMD}"
