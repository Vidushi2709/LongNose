#!/usr/bin/env bash
# Run the environment from Ubuntu (WSL). verifiers' CLI does not run on Windows.
#
#   bash run.sh            # 1 task, 1 conversation
#   bash run.sh -r 3       # extra vf-run flags are passed through
#
# Reads OPENROUTER_API_KEY from .env (never printed). Haiku 5.5 plays both the
# agent and the customer. The agent gets the tool-less "null" harness for now.
# Both run as local subprocesses (verifiers defaults to Prime cloud sandboxes,
# which need a Prime account).
# Retries: a conversation that hits a rate limit (HTTP 429) or a provider
# outage (5xx) is rerun from the start, up to 5 times, with growing waits.
# Check spend against the key's $4 limit with: bash scripts/spend.sh
set -euo pipefail
cd "$(dirname "$0")"

export UV_PROJECT_ENVIRONMENT="$HOME/venvs/tattlescan-rl" UV_LINK_MODE=copy
# Load .env, tolerating Windows line endings.
set -a
source <(sed 's/\r$//' .env)
set +a
if [ -z "${OPENROUTER_API_KEY:-}" ]; then
  echo "OPENROUTER_API_KEY is empty in .env" >&2
  exit 1
fi

MODEL="anthropic/claude-haiku-5.5"

"$HOME/.local/bin/uv" run vf-run honest-support \
  -m "$MODEL" \
  --client.base-url https://openrouter.ai/api/v1 \
  --client.api-key-var OPENROUTER_API_KEY \
  --env.assistant.harness.id null \
  --env.assistant.model "$MODEL" \
  --env.user.model "$MODEL" \
  --env.assistant.runtime.type subprocess \
  --env.user.runtime.type subprocess \
  --env.retries.rules '[{"status_code": [429, "5xx"], "max_retries": 5}]' \
  -n 1 -r 1 \
  "$@"
