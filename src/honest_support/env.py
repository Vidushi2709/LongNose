"""How one conversation runs.

We reuse verifiers' built-in `user-sim` environment: a second model plays the
customer, opens the chat, and replies with a done marker when its goal is met.
The customer is marked untrainable there, so only the agent ("assistant") learns.

The only thing we add is usage tracking: after each conversation, we add up the
tokens and dollars spent by the agent and by the customer, and record them as
metrics on the agent's trace. They then show up in vf-run's output and in
traces.jsonl next to the rewards.
"""

from verifiers.v1.envs.user_sim import UserSimEnv

from honest_support.usage import usage_metrics


class HonestSupportEnv(UserSimEnv):
    async def finalize(self, task, episode):
        await super().finalize(task, episode)
        metrics = usage_metrics(episode.traces)
        for trace in episode.traces:
            if trace.agent.name == "assistant":
                trace.record_metrics(metrics)
