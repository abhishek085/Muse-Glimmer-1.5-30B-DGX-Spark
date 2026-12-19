#!/usr/bin/env bash
# Stop and remove the server container.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh
if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  docker rm -f "$CONTAINER_NAME" >/dev/null && log "Stopped $CONTAINER_NAME"
else
  log "$CONTAINER_NAME is not running"
fi
