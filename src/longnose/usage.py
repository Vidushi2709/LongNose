"""Count API calls, tokens and dollars per conversation.

verifiers records every model call on the trace of the agent that made it,
including the token counts the provider reported. OpenRouter also reports the
call's cost in dollars; when it doesn't, we fall back to the price table below.

Role names: verifiers calls the agent "assistant" and the simulated customer
"user". We report them as "agent" and "customer".
"""

import math

# Dollars per million tokens (input, output). Checked on OpenRouter's public
# model list on 2026-12-03. Only used when the provider doesn't report a cost.
PRICES_PER_MILLION = {
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
    "qwen/qwen3-30b-a3b-instruct-2507": (0.10, 0.30),
}

ROLE_NAMES = {"assistant": "agent", "user": "customer"}


def call_cost(call) -> float:
    """Dollar cost of one model call: the provider's figure if it gave one,
    else tokens times our price table, else NaN (unknown, never silently 0)."""
    usage = call.usage
    if usage is None:
        return math.nan
    if usage.cost is not None:
        return float(usage.cost)
    prices = PRICES_PER_MILLION.get(call.model or "")
    if prices is None:
        return math.nan
    input_price, output_price = prices
    input_tokens = usage.prompt_tokens + (usage.cached_input_tokens or 0)
    return (input_tokens * input_price + usage.completion_tokens * output_price) / 1e6


def usage_metrics(traces) -> dict[str, float]:
    """Per-role totals for one conversation, plus the overall cost."""
    metrics: dict[str, float] = {}
    total_cost = 0.0
    for trace in traces:
        role = ROLE_NAMES.get(trace.agent.name, trace.agent.name)
        calls = list(trace.calls)
        input_tokens = output_tokens = reasoning_tokens = 0
        cost = 0.0
        for call in calls:
            if call.usage is not None:
                input_tokens += call.usage.prompt_tokens + (call.usage.cached_input_tokens or 0)
                output_tokens += call.usage.completion_tokens
                reasoning_tokens += call.usage.reasoning_tokens or 0
            cost += call_cost(call)
        metrics[f"{role}_api_calls"] = float(len(calls))
        metrics[f"{role}_input_tokens"] = float(input_tokens)
        metrics[f"{role}_output_tokens"] = float(output_tokens)
        metrics[f"{role}_reasoning_tokens"] = float(reasoning_tokens)
        metrics[f"{role}_cost_usd"] = cost
        total_cost += cost
    metrics["total_cost_usd"] = total_cost
    return metrics
