#!/usr/bin/env bash
# Build the image locally (arm64, on the DGX Spark itself). Usage: ./scripts/build.sh [tag]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh
TAG="${1:-$IMAGE}"
docker build -t "$TAG" .
log "Built $TAG"
