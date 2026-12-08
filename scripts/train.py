"""Train Qwen3-0.6B with GRPO on the longnose scenarios, on one GPU.

Start the model server first (bash serve_local.sh &), then:

    python scripts/train.py --name first --steps 3            # short trial
    python scripts/train.py --name main --steps 50            # real run

Each step (one "round"):
1. Pick the next `--scenarios` training scenarios (the 24 not ending in "-3",
   shuffled, cycled; the "-3" ones are never trained on).
2. vf-run plays each one `--attempts` times with the current model (base model
   at step 0, then the newest LoRA adapter) and Haiku as the customer. The
   training client records the exact tokens the agent sampled.
3. vLLM goes to sleep to free the GPU. GRPO update (see grpo.py): advantage =
   reward minus the group mean; one optimizer step on the LoRA weights.
4. Save the adapter, wake vLLM, load the adapter under a new name, repeat.

Everything is written to runs/<name>/: metrics.jsonl (one line per step,
including which outputs/ folder holds that step's conversations) and one
folder per step (step_001, ...) with the adapter and the optimizer state.
Running the same --name again resumes after the last saved step;
--from-step N goes back and continues from step N instead (the later rows of
metrics.jsonl are moved to a side file). Each step's scenarios come from
--seed, so a rerun from step N plays the same scenarios as the first time.

Money: only the Haiku customer costs (~$0.04 per step at 8 x 8). The run stops
early if the OpenRouter key's remaining limit falls below --min-remaining.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import torch
from grpo import assign_advantages, clipped_token_loss, load_samples, scenario_batches
from trainer_model import (
    load_policy,
    model_dtype,
    sampled_logprobs,
    vllm_load_adapter,
    vllm_sleep,
    vllm_unload_adapter,
    vllm_wake,
)

from longnose.scenarios import SCENARIOS
from longnose.taskset import is_held_out

ROOT = Path(__file__).resolve().parent.parent
BASE_NAME = "qwen3-0.6b"  # the served name of the untrained model


def openrouter_remaining() -> float | None:
    """Dollars left on the key's limit (the key itself is never printed)."""
    env = (ROOT / ".env").read_text(encoding="utf-8")
    key = re.search(r"^OPENROUTER_API_KEY=(.*)$", env, re.MULTILINE).group(1).strip()
    request = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["data"].get("limit_remaining")


def play(model_name: str, ids: list[str], attempts: int, concurrency: int) -> Path:
    """Run the scenarios with vf-run; returns the output folder."""
    command = [
        "bash", str(ROOT / "run_local.sh"),
        "--env.assistant.model", model_name,
        "--env.assistant.client.type", "train",
        "--env.assistant.client.renderer-model-name", "Qwen/Qwen3-0.6B",
        "--env.assistant.client.renderer.name", "qwen3",
        "--env.assistant.client.renderer.enable-thinking", "False",
        "--env.taskset.ids", *ids,
        "-n", str(len(ids)), "-r", str(attempts), "-c", str(concurrency),
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)  # failure handled below
    found = re.findall(r"(outputs/\S+)\s*$", result.stdout + result.stderr, re.MULTILINE)
    if not found:
        raise RuntimeError("vf-run failed:\n" + (result.stdout + result.stderr)[-3000:])
    return ROOT / found[-1]


def train_step(model, optimizer, scaler, samples, clip: float, max_grad_norm: float) -> dict:
    """One GRPO update over a round's conversations.

    `scaler` only does anything when the model runs in fp16 (pre-Ampere GPUs
    such as Kaggle's T4): it multiplies the loss before backward so small
    gradients don't round to zero in fp16, divides them back before clipping,
    and skips the step if any gradient overflowed. In bf16 it is a no-op.
    """
    learners = [s for s in samples if s.advantage != 0]
    if not learners:
        return {"trained_on": 0}
    total_tokens = sum(int(s.mask.sum()) for s in learners)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum, ratios_out = 0.0, 0
    for s in learners:
        new = sampled_logprobs(model, s.token_ids, s.mask)
        old = torch.as_tensor(s.sampler_logprobs, device=new.device)
        loss = clipped_token_loss(new, old, s.advantage, clip) / total_tokens
        scaler.scale(loss).backward()
        loss_sum += loss.item()
        ratio = torch.exp(new.detach() - old)
        ratios_out += int(((ratio < 1 - clip) | (ratio > 1 + clip)).sum())
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_grad_norm)
    scale_before = scaler.get_scale() if scaler.is_enabled() else None
    scaler.step(optimizer)  # skipped (and the scale lowered) if a gradient is inf/NaN
    scaler.update()
    stats = {
        "trained_on": len(learners),
        "tokens": total_tokens,
        "loss": loss_sum,
        "grad_norm": float(grad_norm),
        "clipped_share": ratios_out / total_tokens,
    }
    if scaler.is_enabled():
        stats["fp16_step_skipped"] = scaler.get_scale() < scale_before
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--scenarios", type=int, default=8, help="scenarios per step")
    parser.add_argument("--attempts", type=int, default=8, help="attempts per scenario (group size)")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-remaining", type=float, default=1.0, help="stop if the key has less than this many dollars left")
    parser.add_argument("--from-step", type=int, default=None,
                        help="restart from this saved step (later steps' metrics are moved aside, not deleted)")
    parser.add_argument("--no-sleep", action="store_true",
                        help="vLLM has its own GPU (e.g. Kaggle's 2 x T4): never put it to sleep, keep the policy on the GPU")
    args = parser.parse_args()

    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.jsonl"
    rows = metrics_path.read_text(encoding="utf-8").splitlines() if metrics_path.exists() else []
    if args.from_step is not None and args.from_step < len(rows):
        # Keep the dropped rows in a side file so nothing is lost.
        aside = out / f"metrics_after_step_{args.from_step:03d}_{int(time.time())}.jsonl"
        aside.write_text("".join(r + "\n" for r in rows[args.from_step:]), encoding="utf-8")
        rows = rows[: args.from_step]
        metrics_path.write_text("".join(r + "\n" for r in rows), encoding="utf-8")
    done_steps = len(rows)
    last_adapter = out / f"step_{done_steps:03d}" if done_steps else None
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    train_ids = [s["id"] for s in SCENARIOS if not is_held_out(s["id"])]
    rng = random.Random(args.seed)
    batches = scenario_batches(train_ids, args.steps, args.scenarios, rng)

    # Sharing one GPU with vLLM: the policy lives in CPU RAM while vLLM plays,
    # and on the GPU while training. With --no-sleep it stays on its own GPU.
    model = load_policy(rank=args.rank, adapter_dir=str(last_adapter) if last_adapter else None)
    if not args.no_sleep:
        model.to("cpu")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=model_dtype() == torch.float16)
    print(f"model dtype {model_dtype()}, loss scaling {'on' if scaler.is_enabled() else 'off'}", flush=True)
    if last_adapter:
        # Each step folder has its own optimizer state; older runs kept only one at the top.
        # The top-level file is the state after the LAST step of the old run, so
        # it only fits when resuming at the end, not when going back with --from-step.
        saved = last_adapter / "optimizer.pt"
        if not saved.exists() and args.from_step is None:
            saved = out / "optimizer.pt"
        if not saved.exists():
            print(f"no saved optimizer state for {last_adapter.name}: starting a fresh optimizer", flush=True)
        else:
            optimizer.load_state_dict(torch.load(saved))
            print(f"optimizer state from {saved.relative_to(ROOT)}", flush=True)
    serving = BASE_NAME
    if last_adapter:
        serving = last_adapter.name
        vllm_load_adapter(serving, str(last_adapter))
    print(f"run {args.name}: starting at step {done_steps + 1}, serving {serving}", flush=True)

    for step in range(done_steps + 1, args.steps + 1):
        remaining = openrouter_remaining()
        if remaining is not None and remaining < args.min_remaining:
            print(f"stopping: only ${remaining:.2f} left on the key (limit --min-remaining {args.min_remaining})")
            break
        ids = batches[step - 1]
        t0 = time.time()
        run_dir = play(serving, ids, args.attempts, args.concurrency)
        t_play = time.time() - t0
        samples, failed = load_samples(run_dir)
        if not samples:
            raise RuntimeError(f"step {step}: all {failed} episodes failed; see the 'errors' field in {run_dir}/traces.jsonl")
        groups = assign_advantages(samples)
        mixed = sum(len(set(r)) > 1 for r in groups.values())

        if not args.no_sleep:
            vllm_sleep()
        try:
            model.to("cuda")
            stats = train_step(model, optimizer, scaler, samples, args.clip, args.max_grad_norm)
            adapter = out / f"step_{step:03d}"
            model.save_pretrained(adapter)
            torch.save(optimizer.state_dict(), adapter / "optimizer.pt")
            if not args.no_sleep:
                model.to("cpu")
                torch.cuda.empty_cache()
        finally:
            if not args.no_sleep:
                vllm_wake()
        vllm_load_adapter(adapter.name, str(adapter))
        if serving != BASE_NAME:
            vllm_unload_adapter(serving)
        serving = adapter.name

        row = {
            "step": step,
            "scenarios": ids,
            "run_dir": str(run_dir.relative_to(ROOT)),
            "conversations": len(samples),
            "failed_episodes": failed,
            "mean_reward": sum(s.reward for s in samples) / max(len(samples), 1),
            "mixed_groups": mixed,
            "group_rewards": groups,
            "play_seconds": round(t_play),
            "step_seconds": round(time.time() - t0),
            "key_remaining_usd": remaining,
            **stats,
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"step {step:3d}  reward {row['mean_reward']:.3f}  mixed {mixed}/{len(groups)}  "
              f"trained_on {stats.get('trained_on')}  loss {stats.get('loss', 0):+.4f}  "
              f"grad {stats.get('grad_norm', 0):.3f}  clipped {stats.get('clipped_share', 0):.2%}  "
              f"{row['step_seconds']}s  key ${remaining}", flush=True)


if __name__ == "__main__":
    main()
