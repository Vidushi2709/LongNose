#!/usr/bin/env bash
# How much of the OpenRouter key's limit has been used. Never prints the key.
set -euo pipefail
cd "$(dirname "$0")/.."
OPENROUTER_API_KEY=$(sed 's/\r$//' .env | sed -n 's/^OPENROUTER_API_KEY=//p')
curl -s https://openrouter.ai/api/v1/key -H "Authorization: Bearer $OPENROUTER_API_KEY" |
  python3 -c 'import json,sys; d=json.load(sys.stdin)["data"]; print(f"used ${d.get("usage",0):.2f} of limit {d.get("limit")} (remaining {d.get("limit_remaining")})")'
