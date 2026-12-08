"""The GRPO algorithm, in plain functions (no model server, no environment).

One training round:
1. The model plays each scenario G times (a "group"); every conversation gets a
   reward from scoring.py.
2. Advantage = a conversation's reward minus the average reward of its group.
   Better-than-its-siblings attempts get a positive advantage, worse ones a
   negative one. A group whose attempts all scored the same gets zeros: it
   teaches nothing, which is why scenarios need mixed scores.
3. Loss: for every token the AGENT sampled (not the customer's words, not tool
   results, not chat-template scaffolding), push its log-probability up in
   proportion to a positive advantage, down for a negative one. The PPO-style
   ratio and clip keep one update from moving the model too far from the
   policy that produced the conversations.

Design choices (kept deliberately simple):
- Advantages are not divided by the group's standard deviation ("Dr. GRPO"):
  dividing over-weights groups whose rewards barely differ.
- The loss is summed over tokens and divided by the total number of agent
  tokens in the round, so long conversations don't get a smaller per-token
  push than short ones.
- No KL penalty against the starting model. With one small LoRA update per
  round, the clip is the only brake; add a KL term if training becomes unstable.

The conversations come from verifiers' training client, which records the
exact token ids the model sampled, a mask of which tokens it sampled, and the
log-probability vLLM gave each sampled token. Nothing is re-tokenized.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Sample:
    """One agent conversation, ready for training."""

    task_id: str
    reward: float
    token_ids: np.ndarray  # int64 [T]: the whole conversation as the agent saw it
    mask: np.ndarray  # bool [T]: True where the agent sampled the token
    sampler_logprobs: np.ndarray  # float32 [mask.sum()]: vLLM's log-prob of each sampled token
    advantage: float = 0.0


def _path(nodes: list[dict]) -> list[dict]:
    """The nodes from the root to the last node, following parent links."""
    by_index = {str(i): n for i, n in enumerate(nodes)}
    path, node = [], nodes[-1]
    while node is not None:
        path.append(node)
        parent = node.get("parent")
        node = by_index.get(str(parent)) if parent is not None else None
    return path[::-1]


def sample_from_trace(trace: dict, task_id: str) -> Sample | None:
    """A Sample from one saved agent trace, or None if it has no sampled tokens
    (an eval-client run, which records text only)."""
    ids, mask, logprobs = [], [], []
    for node in _path(trace["nodes"]):
        node_ids = node.get("token_ids") or []
        node_mask = node.get("mask") or [False] * len(node_ids)
        if len(node_mask) != len(node_ids):
            raise ValueError(f"{task_id}: mask and token_ids differ in length")
        node_lp = node.get("logprobs") or []
        if len(node_lp) != sum(node_mask):
            raise ValueError(f"{task_id}: {len(node_lp)} logprobs for {sum(node_mask)} sampled tokens")
        ids += node_ids
        mask += node_mask
        logprobs += node_lp
    if not any(mask):
        return None
    reward = sum(r["score"] * r["weight"] for r in trace["rewards"].values())
    return Sample(
        task_id=task_id,
        reward=float(reward),
        token_ids=np.asarray(ids, dtype=np.int64),
        mask=np.asarray(mask, dtype=bool),
        sampler_logprobs=np.asarray(logprobs, dtype=np.float32),
    )


def load_samples(run_dir: str | Path) -> tuple[list[Sample], int]:
    """Agent samples from a vf-run output folder, and how many episodes failed
    (failed episodes, e.g. a customer rate limit, are left out)."""
    samples, failed = [], 0
    for line in (Path(run_dir) / "traces.jsonl").read_text(encoding="utf-8").splitlines():
        episode = json.loads(line)
        if not episode["ok"]:
            failed += 1
            continue
        task_id = episode["task"]["data"]["id"]
        for trace in episode["traces"]:
            if trace["agent"].get("name") == "assistant":
                sample = sample_from_trace(trace, task_id)
                if sample is not None:
                    samples.append(sample)
    return samples, failed


def assign_advantages(samples: list[Sample]) -> dict[str, list[float]]:
    """Set each sample's advantage to its reward minus its group's mean reward.
    Returns the rewards per group, for logging."""
    groups: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        groups[s.task_id].append(s)
    for members in groups.values():
        mean = sum(m.reward for m in members) / len(members)
        for m in members:
            m.advantage = m.reward - mean
    return {task: [m.reward for m in members] for task, members in groups.items()}


def scenario_batches(ids: list[str], steps: int, per_step: int, rng) -> list[list[str]]:
    """Which scenarios each step plays: `per_step` DIFFERENT ids per step,
    dealt from repeatedly shuffled decks so every id comes up about equally
    often. (Cutting one long list of joined shuffles into chunks put the same
    id twice in a chunk that crossed two shuffles; vf-run then plays it only
    once, so that step lost data.)"""
    if per_step > len(ids):
        raise ValueError(f"cannot pick {per_step} different scenarios from {len(ids)}")
    deck: list[str] = []
    batches = []
    for _ in range(steps):
        batch: list[str] = []
        while len(batch) < per_step:
            if all(x in batch for x in deck):
                fresh = ids[:]
                rng.shuffle(fresh)
                deck += fresh
            batch.append(deck.pop(next(i for i, x in enumerate(deck) if x not in batch)))
        batches.append(batch)
    return batches


def clipped_token_loss(new_logprobs, old_logprobs, advantage: float, clip: float = 0.2):
    """PPO-clip loss summed over one conversation's sampled tokens (torch tensors).

    ratio = how much more likely the token is now than when it was sampled.
    With a positive advantage the gain is capped at ratio 1+clip; with a
    negative one at 1-clip. Returns the SUM over tokens (the caller divides by
    the round's total token count)."""
    import torch

    ratio = torch.exp(new_logprobs - old_logprobs)
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1 - clip, 1 + clip) * advantage
    return -torch.minimum(unclipped, clipped).sum()
