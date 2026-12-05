#!/usr/bin/env bash
# Find the object the glasses moved. Two desks, then search time and success.
# The console must already be running, and the glasses writer must have saved
# the scene file this script reads.
#   ./find_moved.sh
#   ./find_moved.sh --object white_bottle
#   ./find_moved.sh --dry-plan
set -euo pipefail
STACK=$(dirname "$(readlink -f "$0")")
if [ -z "${OPENAI_API_KEY:-}" ] && [ -f "$STACK/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "$STACK/.env"
    set +a
fi
export QWEN_BACKEND=${QWEN_BACKEND:-openai}
export QWEN_URL=${QWEN_URL:-https://api.openai.com/v1}
export QWEN_MODEL=${QWEN_MODEL:-gpt-4o}
export GO2_AGENT_NAME=${GO2_AGENT_NAME:-gpt-agent}
CONDA=${CONDA:-/home/khang/miniconda3/bin/conda}
ENV_NAME=${CONDA_ENV:-qwen_agent}
PY="$("$CONDA" env list | awk -v n="$ENV_NAME" '$1==n {print $NF}')/bin/python"
[ -x "$PY" ] || { echo "Conda env $ENV_NAME is missing: run $STACK/qwen_agent/setup_env.sh first"; exit 1; }
cd "$STACK/qwen_agent"
exec "$PY" "$STACK/qwen_agent/find_moved.py" "$@"
