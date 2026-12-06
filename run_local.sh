#!/usr/bin/env bash
# Same as run.sh, but the agent is Qwen3-0.6B on this laptop's GPU (vLLM);
# Haiku 5.5 still plays the customer through OpenRouter.
#
#   bash serve_local.sh &        # start the model server first (port 8000)
#   bash run_local.sh -n 30 -r 8 -c 10
set -euo pipefail
cd "$(dirname "$0")"
export LOCAL_KEY=none   # vLLM needs no key, but the client wants a variable name
exec bash run.sh -m qwen3-0.6b \
  --env.assistant.model qwen3-0.6b \
  --env.assistant.client.type eval \
  --env.assistant.client.base-url http://localhost:8000/v1 \
  --env.assistant.client.api-key-var LOCAL_KEY \
  "$@"
