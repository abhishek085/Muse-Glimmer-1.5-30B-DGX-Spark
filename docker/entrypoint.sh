#!/usr/bin/env bash
# Container entrypoint: find or download the weights, then start vLLM with the tuned DGX Spark settings.
# Every setting is an environment variable; any extra arguments are passed straight to `vllm serve`.
set -euo pipefail

MODEL_ID="${MODEL_ID:-meta-models/Muse-Glimmer-1.5-30B-NVFP4}"
DRAFT_ID="${DRAFT_ID:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-muse-glimmer-1.5-30b}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.55}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
SPECULATIVE="${SPECULATIVE:-1}"           # 1 = DFlash-2 drafter on, 0 = plain decoding
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-15}"
SERVED_MODEL_ALIASES="${SERVED_MODEL_ALIASES:-}"   # extra model names clients may send (space separated)
QWEN_THINKING_COMPAT="${QWEN_THINKING_COMPAT:-1}"  # map chat_template_kwargs.enable_thinking=false to reasoning_effort=low
DEFAULT_REASONING_EFFORT="${DEFAULT_REASONING_EFFORT:-}"  # low|medium|high|xhigh; empty = model default (xhigh)

log() { printf '[muse-glimmer] %s\n' "$*" >&2; }

# Writable caches (torch.compile, Triton, FlashInfer) when running as a non-root user.
if [[ ! -w "${HOME:-/nonexistent}" ]]; then export HOME=/cache; fi
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/cache}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/cache/vllm}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/cache/triton}"

# /model and /draft win if a host directory is mounted there; otherwise use (or fill) the HF cache.
resolve() {  # $1 = mount point, $2 = HF repo id
  if [[ -f "$1/config.json" ]]; then echo "$1"; return; fi
  log "No weights mounted at $1; fetching $2 into $HF_HOME (skipped if already cached)..."
  python3 -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))' "$2"
}
MODEL_PATH="$(resolve /model "$MODEL_ID")"
read -r -a NAMES <<< "$SERVED_MODEL_NAME $SERVED_MODEL_ALIASES"
ARGS=(
  --model "$MODEL_PATH" --served-model-name "${NAMES[@]}"
  --host "$HOST" --port "$PORT"
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --enable-prefix-caching
  --reasoning-parser muse_glimmer
  --tool-call-parser muse_glimmer --enable-auto-tool-choice
)
# Clients written for Qwen send chat_template_kwargs.enable_thinking=false. Muse Glimmer uses
# reasoning_effort instead (default xhigh), so prepend one line to its chat template that turns
# enable_thinking=false into reasoning_effort=low (the model's lowest effort; it always reasons a little).
if [[ "$QWEN_THINKING_COMPAT" == 1 && -f "$MODEL_PATH/chat_template.jinja" ]]; then
  mkdir -p /cache/templates
  TEMPLATE=/cache/templates/chat_template.qwen_compat.jinja
  { printf '%s\n' "{%- if enable_thinking is defined and enable_thinking == false -%}{%- set reasoning_effort = 'low' -%}{%- endif -%}"
    cat "$MODEL_PATH/chat_template.jinja"; } > "$TEMPLATE"
  ARGS+=(--chat-template "$TEMPLATE")
  log "Qwen compatibility: enable_thinking=false -> reasoning_effort=low"
fi
if [[ -n "$DEFAULT_REASONING_EFFORT" ]]; then
  case "$DEFAULT_REASONING_EFFORT" in low|medium|high|xhigh) ;; *) log "Invalid DEFAULT_REASONING_EFFORT=$DEFAULT_REASONING_EFFORT"; exit 1 ;; esac
  ARGS+=(--default-chat-template-kwargs "{\"reasoning_effort\": \"$DEFAULT_REASONING_EFFORT\"}")
  log "Default reasoning_effort: $DEFAULT_REASONING_EFFORT (requests can override)"
fi
if [[ "$SPECULATIVE" == 1 ]]; then
  DRAFT_PATH="$(resolve /draft "$DRAFT_ID")"
  ARGS+=(--speculative-config "{\"method\": \"dflash\", \"model\": \"$DRAFT_PATH\", \"num_speculative_tokens\": $NUM_SPEC_TOKENS}")
  log "DFlash-2 drafter: $DRAFT_PATH ($NUM_SPEC_TOKENS draft tokens)"
fi
log "Model: $MODEL_PATH -> http://$HOST:$PORT/v1 (served as ${NAMES[*]})"
exec vllm serve "${ARGS[@]}" "$@"
