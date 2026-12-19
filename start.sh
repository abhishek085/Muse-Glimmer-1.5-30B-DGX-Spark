#!/usr/bin/env bash
# Serve Muse Glimmer 1.5 30B NVFP4 (+ DFlash-2 drafter) with vLLM on an NVIDIA DGX Spark.
#
# Usage: ./start.sh [restart] [extra vllm serve args]
#   ./start.sh                     # start in the background on 0.0.0.0:8000
#   ./start.sh restart             # stop, then start again
#   SPECULATIVE=0 ./start.sh restart   # without the drafter (for comparison)
#   DRY_RUN=1 ./start.sh           # print the docker command and exit
#
# Weights: uses MODEL_DIR / DRAFT_DIR if set, else your Hugging Face cache (HF_CACHE), else
# ~/models/hf/<repo name>/, and downloads anything missing into the HF cache on first start.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help|-h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
esac
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

running() { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
command -v docker >/dev/null || die "docker is not installed"

if (( ! DRY )); then
  if [[ "$MODE" == start ]] && running; then
    log "$CONTAINER_NAME is already running on port $PORT. Use ./start.sh restart or ./stop.sh."; exit 0
  fi
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    log "Pulling $IMAGE ..."
    docker pull "$IMAGE" || die "Could not pull $IMAGE. Build it locally with ./scripts/build.sh"
  fi
  [[ "$MODE" == restart ]] && ./stop.sh >/dev/null 2>&1 || true
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
fi

mkdir -p "$HF_CACHE" "$CACHE_DIR"
MOUNTS=(-v "$HF_CACHE:/huggingface" -v "$(readlink -f "$CACHE_DIR"):/cache")
for pair in "MODEL_DIR:/model:$MODEL_ID" "DRAFT_DIR:/draft:$DRAFT_ID"; do
  var="${pair%%:*}"; rest="${pair#*:}"; target="${rest%%:*}"; repo="${rest#*:}"
  dir="${!var:-}"
  if [[ -n "$dir" ]]; then
    [[ -f "$dir/config.json" ]] || die "$var=$dir has no config.json"
    MOUNTS+=(-v "$(readlink -f "$dir"):$target:ro")
    log "Using $repo from $dir"
  elif [[ -n "$(hf_snapshot "$repo")" ]]; then
    log "Using $repo from the HF cache ($HF_CACHE)"
  elif [[ -f "$MODELS_ROOT/${repo##*/}/config.json" ]]; then
    MOUNTS+=(-v "$(readlink -f "$MODELS_ROOT/${repo##*/}"):$target:ro")
    log "Using $repo from $MODELS_ROOT/${repo##*/}"
  else
    log "$repo not found locally; the container will download it into $HF_CACHE"
  fi
done

# Run as your own user so downloads in the HF cache stay owned by you. If the cache was
# created by a root container earlier and is not writable, fall back to root.
USER_ARGS=(--user "$(id -u):$(id -g)")
if [[ ! -w "$HF_CACHE" ]] || { [[ -d "$HF_CACHE/hub" ]] && [[ ! -w "$HF_CACHE/hub" ]]; } || [[ ! -w "$CACHE_DIR" ]]; then
  log "WARNING: $HF_CACHE or $CACHE_DIR is not writable by $(id -un); running the container as root."
  USER_ARGS=()
fi

DOCKER_CMD=(
  docker run -d --name "$CONTAINER_NAME"
  --gpus all --ipc host --network host
  --ulimit memlock=-1 --ulimit stack=67108864
  --restart "$RESTART"
  "${USER_ARGS[@]}" "${MOUNTS[@]}"
  -e HF_TOKEN
  -e "MODEL_ID=$MODEL_ID" -e "DRAFT_ID=$DRAFT_ID" -e "SERVED_MODEL_NAME=$SERVED_MODEL_NAME"
  -e "SERVED_MODEL_ALIASES=$SERVED_MODEL_ALIASES" -e "QWEN_THINKING_COMPAT=$QWEN_THINKING_COMPAT"
  -e "DEFAULT_REASONING_EFFORT=$DEFAULT_REASONING_EFFORT"
  -e "HOST=$HOST" -e "PORT=$PORT" -e "MAX_MODEL_LEN=$MAX_MODEL_LEN"
  -e "GPU_MEMORY_UTILIZATION=$GPU_MEMORY_UTILIZATION" -e "MAX_NUM_SEQS=$MAX_NUM_SEQS"
  -e "KV_CACHE_DTYPE=$KV_CACHE_DTYPE" -e "SPECULATIVE=$SPECULATIVE" -e "NUM_SPEC_TOKENS=$NUM_SPEC_TOKENS"
  "$IMAGE" "$@"
)
if (( DRY )); then printf 'DRY_RUN: %q ' "${DOCKER_CMD[@]}"; echo; exit 0; fi

log "Starting $CONTAINER_NAME ($MODEL_ID) on $HOST:$PORT ..."
"${DOCKER_CMD[@]}" >/dev/null

API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
URL="http://$API_HOST:$PORT"
log "Waiting for $URL/v1/models (first start: download + ~5 min compile). Logs: docker logs -f $CONTAINER_NAME"
deadline=$((SECONDS + WAIT_TIMEOUT))
until curl -sf --max-time 3 "$URL/v1/models" >/dev/null 2>&1; do
  running || { docker logs --tail 40 "$CONTAINER_NAME" >&2 || true; die "$CONTAINER_NAME exited"; }
  (( SECONDS < deadline )) || { docker logs --tail 40 "$CONTAINER_NAME" >&2 || true; die "timed out"; }
  sleep 5
done
log "Ready: $SERVED_MODEL_NAME at http://$HOST:$PORT/v1"
