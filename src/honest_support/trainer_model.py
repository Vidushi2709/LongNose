"""The model side of training: load Qwen3-0.6B with a LoRA adapter, compute
the log-probability of the agent's tokens, and talk to the vLLM server
(sleep, wake, load a new adapter).

Memory note (6 GB laptop GPU): a full logits tensor for a 5,000-token
conversation would be 5,000 x 152,000 vocabulary entries, several GB. So the
model's final layer is applied only at the positions the agent sampled.
"""

from __future__ import annotations

import json
import urllib.request

import numpy as np
import torch

BASE_MODEL = "Qwen/Qwen3-0.6B"
VLLM_URL = "http://127.0.0.1:8000"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def model_dtype() -> torch.dtype:
    """bf16 on GPUs that have it in hardware (compute capability 8.0+, e.g. the
    laptop's RTX 3050), fp16 on older ones (Kaggle's T4 is 7.5). vLLM's default
    dtype makes the same choice, so trainer and sampler agree on the format.
    (torch.cuda.is_bf16_supported() is not used: it says yes on a T4 too,
    because it counts slow software emulation.)"""
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def load_policy(rank: int = 16, alpha: int = 32, adapter_dir: str | None = None, device: str = "cuda"):
    """The base model in bf16 (fp16 on pre-Ampere GPUs, see model_dtype) with a
    trainable LoRA adapter (new, or loaded from disk). PEFT keeps the adapter
    weights themselves in fp32."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=model_dtype()).to(device)
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    base.config.use_cache = False
    if adapter_dir:
        return PeftModel.from_pretrained(base, adapter_dir, is_trainable=True)
    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    return get_peft_model(base, config)


def sampled_logprobs(model, token_ids: np.ndarray, mask: np.ndarray, device: str = "cuda") -> torch.Tensor:
    """Log-probability, under `model`, of every token where `mask` is True,
    given everything before it. Same order and length as the recorded
    sampler log-probs."""
    ids = torch.as_tensor(token_ids, device=device).unsqueeze(0)
    # Position i's hidden state predicts token i+1, so token t is scored at t-1.
    targets = torch.as_tensor(np.flatnonzero(mask), device=device)
    if (targets == 0).any():
        raise ValueError("the first token cannot be a sampled token")
    hidden = model.get_base_model().model(input_ids=ids).last_hidden_state[0]  # [T, H]
    logits = model.get_base_model().lm_head(hidden[targets - 1]).float()  # [N, V]
    return torch.log_softmax(logits, dim=-1).gather(1, ids[0, targets].unsqueeze(1)).squeeze(1)


# --- the vLLM server ---------------------------------------------------------


def _post(path: str, body: dict | None = None, timeout: float = 300) -> str:
    data = json.dumps(body).encode() if body is not None else b""
    request = urllib.request.Request(
        VLLM_URL + path, data=data, method="POST", headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode()
    except urllib.error.HTTPError as e:
        # Keep vLLM's own explanation (e.g. "already loaded"); urllib drops it otherwise.
        raise RuntimeError(f"vLLM {path} -> HTTP {e.code}: {e.read().decode(errors='replace')[:1000]}") from e


def vllm_sleep() -> None:
    """Free the GPU: vLLM moves its weights to CPU RAM and drops its cache."""
    _post("/sleep?level=1")


def vllm_wake() -> None:
    _post("/wake_up")


def vllm_load_adapter(name: str, path: str) -> None:
    """Load the adapter at `path` under `name`. If the server already holds an
    adapter by that name (a rerun on a live server: a repeated trial, or
    --from-step), it is dropped first, so vLLM serves the new weights rather
    than refusing with 400 or keeping stale ones."""
    try:
        vllm_unload_adapter(name)
    except RuntimeError:
        pass  # not loaded: the normal case
    _post("/v1/load_lora_adapter", {"lora_name": name, "lora_path": path})


def vllm_unload_adapter(name: str) -> None:
    _post("/v1/unload_lora_adapter", {"lora_name": name})
