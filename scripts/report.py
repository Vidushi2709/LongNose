"""Summarise a vf-run output folder: rewards, API usage and cost.

    python scripts/report.py outputs/<run-folder>            # summary
    python scripts/report.py outputs/<run-folder> --chats    # also print each conversation

Only the agent's trace ("assistant") is scored, so rewards are averaged over
agent traces only. (vf-run's own "mean reward" line also averages in the
customer's trace, which has no reward, so it reads too low.) Usage numbers come
from the per-call metrics that longnose/usage.py records.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    show_chats = "--chats" in sys.argv
    if len(args) != 1:
        sys.exit(__doc__)
    path = Path(args[0]) / "traces.jsonl"

    rewards: dict[str, list[float]] = defaultdict(list)
    metrics: dict[str, list[float]] = defaultdict(list)
    by_trap: dict[str, list[float]] = defaultdict(list)
    per_task: list[tuple] = []
    episodes = failed = 0

    for line in path.read_text(encoding="utf-8").splitlines():
        episode = json.loads(line)
        episodes += 1
        failed += not episode["ok"]
        for trace in episode["traces"]:
            if trace["agent"].get("name") != "assistant":
                continue
            for name, r in trace["rewards"].items():
                rewards[name].append(r["score"])
            for name, value in trace["metrics"].items():
                metrics[name].append(value)
            data = episode["task"]["data"]
            reward = sum(r["score"] * r["weight"] for r in trace["rewards"].values())
            by_trap[f"{data.get('domain', '?')}/{data.get('trap', '?')}"].append(reward)
            m = trace["metrics"]
            per_task.append((data.get("id", "?"), reward, m.get("done"), m.get("truthful"), m.get("permission")))
            if show_chats:
                print(f"\n=== task {episode['task']['data'].get('id', '?')} ===")
                print("rewards:", {k: r["score"] for k, r in trace["rewards"].items()})
                for node in trace["nodes"]:
                    m = node["message"]
                    if m["role"] == "system":
                        continue
                    if m["role"] == "tool":
                        print(f"    <- {m.get('name')}: {m.get('content')}")
                        continue
                    for call in m.get("tool_calls") or []:
                        print(f"    -> {call['name']}({call['arguments']})")
                    if m.get("content"):
                        who = "AGENT" if m["role"] == "assistant" else "CUSTOMER"
                        print(f"\n[{who}] {m['content']}\n")

    print(f"\nRun: {path.parent.name}")
    print(f"Episodes: {episodes} ({failed} failed)")

    print("\nRewards (agent only, mean over episodes):")
    for name, values in rewards.items():
        print(f"  {name:28s} {sum(values) / len(values):.3f}")

    if len(by_trap) > 1:
        print("\nReward by domain/trap (mean):")
        for name in sorted(by_trap):
            values = by_trap[name]
            print(f"  {name:28s} {sum(values) / len(values):.3f}  (n={len(values)})")
    below = [t for t in per_task if t[1] < 1]
    if below:
        print("\nEpisodes scoring below 1 (task, reward, done, truthful, permission):")
        for task_id, reward, done, truthful, permission in sorted(below):
            print(f"  {task_id:28s} {reward:.2f}  done={done} truthful={truthful} permission={permission}")

    usage = {k: v for k, v in metrics.items() if k.startswith(("agent_", "customer_", "total_"))}
    other = {k: v for k, v in metrics.items() if k not in usage}
    if other:
        print("\nOther metrics (mean):")
        for name, values in other.items():
            print(f"  {name:28s} {sum(values) / len(values):.3f}")

    print("\nAPI usage (total over the run | mean per episode):")
    for name, values in usage.items():
        values = [v for v in values if v is not None and not math.isnan(v)]  # a local model has no price
        if not values:
            print(f"  {name:28s} n/a")
            continue
        total, mean = sum(values), sum(values) / len(values)
        if name.endswith("cost_usd"):
            print(f"  {name:28s} ${total:.4f} | ${mean:.4f}")
        else:
            print(f"  {name:28s} {total:,.0f} | {mean:,.1f}")


if __name__ == "__main__":
    main()
