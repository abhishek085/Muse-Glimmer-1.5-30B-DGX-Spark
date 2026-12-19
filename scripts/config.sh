#!/usr/bin/env bash
# Defaults for start.sh / stop.sh. Override any of them in ./.env (see .env.example) or the environment.
# Precedence: environment > .env > defaults below.
if [[ -f ./.env ]]; then _env_saved="$(export -p)"; set -a; source ./.env; set +a; eval "$_env_saved"; unset _env_saved; fi

IMAGE="${IMAGE:-ghcr.io/abhishek085/muse-glimmer-1.5-30b-dgx-spark:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-muse-glimmer-1.5-30b}"

MODEL_ID="${MODEL_ID:-meta-models/Muse-Glimmer-1.5-30B-NVFP4}"
DRAFT_ID="${DRAFT_ID:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"   # weights are found here, or downloaded here
MODEL_DIR="${MODEL_DIR:-}"                         # optional: a plain folder with the model (e.g. hf download --local-dir)
DRAFT_DIR="${DRAFT_DIR:-}"                         # optional: same for the drafter
MODELS_ROOT="${MODELS_ROOT:-$HOME/models/hf}"       # also checked: $MODELS_ROOT/<repo name>/ (layout used by other DGX Spark recipes)
CACHE_DIR="${CACHE_DIR:-./.cache}"                 # torch.compile / Triton caches, makes restarts faster

SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-muse-glimmer-1.5-30b}"
SERVED_MODEL_ALIASES="${SERVED_MODEL_ALIASES:-}"   # e.g. the model name an existing client already sends
QWEN_THINKING_COMPAT="${QWEN_THINKING_COMPAT:-1}"
DEFAULT_REASONING_EFFORT="${DEFAULT_REASONING_EFFORT:-}"  # low|medium|high|xhigh; empty = model default (xhigh)
RESTART="${RESTART:-unless-stopped}"               # docker restart policy: unless-stopped | no | always
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.55}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
SPECULATIVE="${SPECULATIVE:-1}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-15}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-2400}"  # first start may download ~19 GB, then compiles for ~5 min

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf '[%s] ERROR: %s\n' "$(date +%H:%M:%S)" "$*" >&2; exit 1; }

# First snapshot of a repo in the HF hub cache, or empty.
hf_snapshot() {
  local d="$HF_CACHE/hub/models--${1//\//--}/snapshots"
  [[ -d "$d" ]] && find "$d" -mindepth 1 -maxdepth 1 -type d | head -n 1
}
