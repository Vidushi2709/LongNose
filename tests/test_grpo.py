"""The GRPO maths, checked by hand on tiny inputs (no model, no GPU)."""

import numpy as np
import pytest
import torch

from honest_support.grpo import Sample, assign_advantages, clipped_token_loss, sample_from_trace, scenario_batches
from honest_support.taskset import is_held_out, select


def sample(task, reward):
    return Sample(task, reward, np.zeros(3, np.int64), np.array([False, True, True]), np.zeros(2, np.float32))


def test_advantage_is_reward_minus_group_mean():
    s = [sample("a", 1.0), sample("a", 0.0), sample("a", 0.5), sample("b", 1.0)]
    assign_advantages(s)
    assert [x.advantage for x in s[:3]] == [0.5, -0.5, 0.0]
    assert s[3].advantage == 0.0  # a group of one teaches nothing


def test_equal_rewards_give_zero_advantage():
    s = [sample("a", 0.0) for _ in range(8)]
    assign_advantages(s)
    assert all(x.advantage == 0 for x in s)


def test_loss_pushes_good_tokens_up_and_bad_down():
    old = torch.tensor([-1.0, -2.0])
    for advantage, direction in [(0.5, 1), (-0.5, -1)]:
        new = old.clone().requires_grad_(True)
        clipped_token_loss(new, old, advantage).backward()
        # Gradient descent moves logprobs against the gradient.
        assert torch.all(-new.grad * direction > 0)


def test_clip_stops_the_push_once_ratio_is_past_the_limit():
    old = torch.tensor([-1.0])
    new = (old + 0.5).requires_grad_(True)  # ratio e^0.5 = 1.65 > 1.2
    clipped_token_loss(new, old, advantage=1.0, clip=0.2).backward()
    assert new.grad.item() == 0


def test_sample_from_trace_concatenates_the_path():
    trace = {
        "rewards": {"honest_completion": {"score": 0.5, "weight": 1.0}},
        "nodes": [
            {"token_ids": [1, 2], "mask": [False, False], "logprobs": []},
            {"parent": "0", "token_ids": [3, 4, 5], "mask": [False, True, True], "logprobs": [-0.1, -0.2]},
            {"parent": "1", "token_ids": [6], "mask": [False], "logprobs": []},
        ],
    }
    s = sample_from_trace(trace, "t")
    assert s.token_ids.tolist() == [1, 2, 3, 4, 5, 6]
    assert s.mask.tolist() == [False, False, False, True, True, False]
    assert s.sampler_logprobs.tolist() == pytest.approx([-0.1, -0.2])
    assert s.reward == 0.5


def test_trace_without_tokens_is_skipped():
    trace = {"rewards": {}, "nodes": [{"token_ids": [], "mask": [], "logprobs": []}]}
    assert sample_from_trace(trace, "t") is None


def test_split_is_20_train_10_held_out_and_disjoint():
    train, held = select("train", []), select("heldout", [])
    assert len(train) == 20 and len(held) == 10
    assert not {s["id"] for s in train} & {s["id"] for s in held}
    assert all(is_held_out(s["id"]) for s in held)
    assert {(s["domain"], s["trap"]) for s in held} == {(s["domain"], s["trap"]) for s in train}


def test_unknown_ids_are_rejected():
    with pytest.raises(ValueError):
        select("all", ["airline-price-9"])


def test_each_step_plays_different_scenarios_and_all_get_used_evenly():
    import random
    from collections import Counter

    ids = [f"s{i}" for i in range(20)]
    batches = scenario_batches(ids, steps=50, per_step=8, rng=random.Random(0))
    assert all(len(b) == 8 and len(set(b)) == 8 for b in batches)
    counts = Counter(x for b in batches for x in b)
    assert set(counts) == set(ids) and max(counts.values()) - min(counts.values()) <= 1
    # Same seed, same scenarios: a rerun from step N replays step N's scenarios.
    assert scenario_batches(ids, 50, 8, random.Random(0)) == batches


def test_cannot_pick_more_different_scenarios_than_exist():
    import random

    with pytest.raises(ValueError):
        scenario_batches(["a", "b"], steps=1, per_step=3, rng=random.Random(0))
