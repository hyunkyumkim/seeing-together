#!/usr/bin/env bash
# Ask GPT to find an object from the initial scene. Three desks, then the search time is logged.
#   ./ask_gpt.sh "Where is the white bottle?"
# The OpenAI key is loaded from robot_stack/.env when OPENAI_API_KEY is unset.
# Times are appended to qwen_agent/runs/baseline_times.jsonl
set -euo pipefail
STACK=$(dirname "$(readlink -f "$0")")
if [ -z "${OPENAI_API_KEY:-}" ] && [ -f "$STACK/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "$STACK/.env"
    set +a
fi
export QWEN_BACKEND=openai
export QWEN_URL=${QWEN_URL:-https://api.openai.com/v1}
export QWEN_MODEL=${QWEN_MODEL:-gpt-4o}
export GO2_AGENT_NAME=${GO2_AGENT_NAME:-gpt-agent}
export GO2_BASELINE=1
export GO2_TRIALS=3
export GO2_SCENE=${GO2_SCENE:-$(dirname "$STACK")/memory_unmerge/fixtures/initial_scene.json}
export GO2_TIME_LOG=${GO2_TIME_LOG:-$STACK/qwen_agent/runs/baseline_times.jsonl}
exec "$STACK/qwen_agent/run.sh" "$@"
