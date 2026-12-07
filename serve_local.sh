#!/usr/bin/env bash
# Serve Qwen3-0.6B on the laptop GPU with an OpenAI-style API on port 8000.
# Log: ~/vllm.log
#
# - Thinking is turned off; tool calls use Qwen's "hermes" format.
# - Scale-out endpoints: /inference/v1/generate, which verifiers' training
#   client uses so every conversation records the exact tokens sampled.
# - LoRA: the trainer saves a LoRA adapter after each step and loads it here
#   under a new name (runtime LoRA updating), without restarting the server.
# - Sleep mode: the trainer asks vLLM to free the GPU while it trains, then
#   wakes it (the /sleep and /wake_up endpoints need VLLM_SERVER_DEV_MODE=1).
#   The server listens on 127.0.0.1 only, so nothing outside this laptop can reach it.
#   NO_SLEEP_MODE=1 leaves sleep mode off (Kaggle: vLLM has its own GPU, never sleeps).
# - Number format: bf16 on GPUs with compute capability 8.0+ (the laptop's RTX
#   3050), fp16 below that (Kaggle's T4). Same rule as model_dtype() in
#   trainer_model.py, so the trainer and vLLM score tokens in the same format.
#   Uses the first GPU this process can see (set CUDA_VISIBLE_DEVICES to pick one).
set -euo pipefail
cd "$(dirname "$0")"
export UV_PROJECT_ENVIRONMENT="$HOME/venvs/tattlescan-rl" UV_LINK_MODE=copy
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True VLLM_SERVER_DEV_MODE=1
gpu="${CUDA_VISIBLE_DEVICES:-0}"
cap=$(nvidia-smi -i "${gpu%%,*}" --query-gpu=compute_cap --format=csv,noheader)
if [ "${cap%%.*}" -ge 8 ]; then DTYPE=bfloat16; else DTYPE=float16; fi
SLEEP_ARGS=(--enable-sleep-mode)
if [ "${NO_SLEEP_MODE:-}" = 1 ]; then SLEEP_ARGS=(); fi
exec "$HOME/.local/bin/uv" run vllm serve Qwen/Qwen3-0.6B --served-model-name qwen3-0.6b --dtype "$DTYPE" \
  --host 127.0.0.1 --port 8000 \
  --gpu-memory-utilization 0.8 --max-model-len 8192 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --enable-scale-out \
  --enable-lora --max-lora-rank 16 --max-loras 2 \
  ${SLEEP_ARGS[@]+"${SLEEP_ARGS[@]}"} > "$HOME/vllm.log" 2>&1
