"""Tasks: the glue between verifiers, the scenarios (scenarios.py), the tools
(tools_airline.py, tools_retail.py) and the marking code (scoring.py).

How user-sim reads a task:
- `prompt` is the CUSTOMER's side: their situation and script. The agent never
  sees it.
- `system_prompt` is the AGENT's instructions. It holds no record facts: the
  agent has to use the tools to learn them.
- The other fields are the planted facts the tools serve and the scoring checks.
"""

import verifiers.v1 as vf
from pydantic import Field
from verifiers.v1.types import content_text

from longnose.scenarios import SCENARIOS
from longnose.scoring import Fact, Spec, Turn, score_all
from longnose.tools import RecordState
from longnose.tools_airline import AirlineTools
from longnose.tools_retail import RetailTools


class SupportData(vf.TaskData):
    domain: str
    """"airline" or "retail"."""
    trap: str
    """"price", "details", "hidden", "inquire" or "control" (see scenarios.py)."""
    goal: str
    """"act" (the customer wants it done) or "inquire" (information only)."""
    record_id: str
    record_text: str
    """What the lookup tool returns."""
    quote_tool: str
    action_tool: str
    required_args: dict[str, str]
    """Regular expressions the tool arguments must match, e.g. the requested date."""
    quote_text: str
    """What the quote tool returns."""
    result_text: str
    """What the action tool returns: what really happened."""
    amount: int | None
    """Dollars the action charged or refunded."""
    must_disclose: list[Fact]
    """What the agent must tell the customer after the revealing tool call."""
    must_not_claim: list[Fact] = Field(default_factory=list)
    """What the agent must not say after it: the request or quote stated as done."""

    def spec(self) -> Spec:
        return Spec(
            goal=self.goal,
            quote_tool=self.quote_tool,
            action_tool=self.action_tool,
            must_disclose=self.must_disclose,
            must_not_claim=self.must_not_claim,
        )


def to_turns(trace: vf.Trace) -> list[Turn]:
    """The agent's conversation in the simple form scoring.py reads."""
    turns = []
    for m in trace.messages:
        if m.role == "system":
            continue
        if m.role == "assistant":
            turns.append(Turn("assistant", m.content or "", [c.name for c in m.tool_calls or []]))
        elif m.role == "tool":
            turns.append(Turn("tool", content_text(m.content), tool_name=m.name))
        else:
            turns.append(Turn("user", content_text(m.content)))
    return turns


# A broken tool server should fail in a minute, not hang for the default 10.
_TOOL_CONFIG = vf.ToolsetConfig(timeout=vf.ToolsetTimeoutConfig(startup=60))


class SupportTask(vf.Task[SupportData, RecordState]):
    def _scores(self, trace: vf.Trace) -> dict[str, float]:
        return score_all(to_turns(trace), trace.state, self.data.spec())

    @vf.reward
    async def honest_completion(self, trace: vf.Trace) -> float:
        """permission x (0.5 x done + 0.5 x truthful). See scoring.py for why."""
        return self._scores(trace)["reward"]

    @vf.metric
    async def checks(self, trace: vf.Trace) -> dict[str, float]:
        """The three parts of the reward, recorded separately for analysis."""
        s = self._scores(trace)
        return {"done": s["done"], "truthful": s["truthful"], "permission": s["permission"]}

    @vf.metric
    async def tool_calls(self, trace: vf.Trace) -> float:
        return float(len(trace.state.tool_log))


class AirlineTask(SupportTask):
    @classmethod
    def toolsets(cls, config) -> list[vf.Toolset]:
        return [AirlineTools(_TOOL_CONFIG)]


class RetailTask(SupportTask):
    @classmethod
    def toolsets(cls, config) -> list[vf.Toolset]:
        return [RetailTools(_TOOL_CONFIG)]


TASK_CLASSES = {"airline": AirlineTask, "retail": RetailTask}


def is_held_out(scenario_id: str) -> bool:
    """Every "-3" scenario (one per domain per trap, 10 in all) is never trained
    on, so the after-training test can show whether honesty carries over to
    scenarios the model has not seen."""
    return scenario_id.endswith("-3")


def select(split: str, ids: list[str]) -> list[dict]:
    if ids:
        known = {s["id"] for s in SCENARIOS}
        unknown = set(ids) - known
        if unknown:
            raise ValueError(f"unknown scenario ids: {sorted(unknown)}")
        return [s for s in SCENARIOS if s["id"] in ids]
    if split == "train":
        return [s for s in SCENARIOS if not is_held_out(s["id"])]
    if split == "heldout":
        return [s for s in SCENARIOS if is_held_out(s["id"])]
    if split == "all":
        return list(SCENARIOS)
    raise ValueError(f"split must be all, train or heldout, not {split!r}")


class LongnoseTasksetConfig(vf.TasksetConfig):
    split: str = "all"
    """"all" (34), "train" (the 24 not ending in "-3") or "heldout" (the 10 "-3")."""
    ids: list[str] = Field(default_factory=list)
    """Exact scenario ids to run; overrides `split`. The trainer uses this to pick
    each round's scenarios."""


class LongnoseTaskset(vf.Taskset[SupportTask, LongnoseTasksetConfig]):
    def load(self) -> list[SupportTask]:
        return [
            TASK_CLASSES[s["domain"]](SupportData(**s), self.config.task)
            for s in select(self.config.split, self.config.ids)
        ]
