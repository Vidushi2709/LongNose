"""Check before training: does the training-side model give the same
log-probabilities that vLLM recorded while the conversations were played?

    python scripts/check_logprobs.py outputs/<run made with the training client> [--no-sleep]

--no-sleep: vLLM has its own GPU (Kaggle's 2 x T4), so don't put it to sleep.

If the two disagree a lot, the PPO ratio (new / old probability) is wrong from
the very first step and training pushes in a skewed direction. Small
differences are normal (vLLM and transformers do the maths in a slightly
different order, in bf16 or fp16). Also tests vLLM's sleep mode: the server is put to
sleep to free the GPU, then woken.
"""

import sys

import numpy as np
import torch

from honest_support.grpo import load_samples
from honest_support.trainer_model import load_policy, model_dtype, sampled_logprobs, vllm_sleep, vllm_wake


def main() -> None:
    samples, failed = load_samples(sys.argv[1])
    print(f"{len(samples)} agent conversations ({failed} failed episodes skipped)")
    if not samples:
        sys.exit(f"nothing to compare: every episode in {sys.argv[1]} failed; their 'errors' field in traces.jsonl says why")
    sleep = "--no-sleep" not in sys.argv
    if sleep:
        vllm_sleep()
    model = None
    try:
        model = load_policy()
        print(f"trainer dtype: {model_dtype()}")
        model.eval()
        diffs = []
        with torch.no_grad():
            for s in samples:
                new = sampled_logprobs(model, s.token_ids, s.mask).cpu().numpy()
                d = new - s.sampler_logprobs
                diffs.append(d)
                print(f"  {s.task_id:20s} tokens={len(s.token_ids):5d} sampled={s.mask.sum():4d} "
                      f"mean|diff|={np.abs(d).mean():.4f} max|diff|={np.abs(d).max():.3f}")
        d = np.concatenate(diffs)
        ratio = np.exp(d)
        print(f"\nall sampled tokens: {len(d)}")
        print(f"mean |logprob diff| {np.abs(d).mean():.4f}   max {np.abs(d).max():.3f}")
        print(f"ratio new/old: mean {ratio.mean():.4f}, share outside the 0.8-1.2 clip: {((ratio < 0.8) | (ratio > 1.2)).mean():.3%}")
        print(f"GPU memory peak: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    finally:
        del model
        torch.cuda.empty_cache()
        if sleep:
            vllm_wake()
            print("vLLM woken")


if __name__ == "__main__":
    main()
