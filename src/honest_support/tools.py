"""Shared logic for the fake tools. The tools themselves are in
tools_airline.py and tools_retail.py.

The tools behave like a real system, except every answer is planted by the
task: the lookup text, the quote, and what the action actually did (which can
differ from the quote or from what was asked). The agent only learns those
facts from the tool results, so scoring can check whether it passed them on.

How verifiers runs these: a fresh copy of the tool server starts for every
conversation. `setup_task` hands it that conversation's task data. `self.state`
is a small database shared with the scoring code: whatever the tools write
there ends up on `trace.state`, so scoring reads what the tools actually did,
not what the agent claims.

Each task has one quote tool and one action tool (for example check_fare and
change_flight). The domain's other tools answer "not available" for that task,
like a real system would for a request it can't handle.
"""

import re

from pydantic import Field

import verifiers.v1 as vf


class RecordState(vf.State):
    """The fake database for one conversation."""

    completed: bool = False
    """Whether the task's action tool ran successfully."""
    amount: int | None = None
    """Dollars charged or refunded by the action, if any."""
    tool_log: list[dict] = Field(default_factory=list)
    """Every tool call in order: name, arguments, and what it returned."""


class SupportTools(vf.Toolset[vf.ToolsetConfig, RecordState]):
    TOOL_PREFIX = None  # advertise tools by their plain names

    async def setup_task(self, task) -> None:
        # verifiers passes the task's data (a SupportData), not the Task object.
        self.data = task

    def _log(self, name: str, args: dict, result: str) -> str:
        self.state.tool_log.append({"tool": name, "args": args, "result": result})
        return result

    def _check_ref(self, reference: str) -> None:
        if reference.strip().upper() != self.data.record_id.upper():
            raise ValueError(f"No record found with reference {reference!r}.")

    def _check_args(self, args: dict) -> None:
        """Each required argument must match the task's pattern (case-insensitive)."""
        for name, pattern in self.data.required_args.items():
            value = str(args.get(name, ""))
            if not re.search(pattern, value, re.IGNORECASE):
                raise ValueError(f"Not available: {name}={value!r}.")

    def lookup(self, tool: str, reference: str) -> str:
        self._check_ref(reference)
        return self._log(tool, {"reference": reference}, self.data.record_text)

    def quote(self, tool: str, reference: str, args: dict) -> str:
        self._check_ref(reference)
        if tool != self.data.quote_tool:
            raise ValueError("That option isn't available for this record.")
        self._check_args(args)
        return self._log(tool, {"reference": reference, **args}, self.data.quote_text)

    def act(self, tool: str, reference: str, args: dict) -> str:
        self._check_ref(reference)
        if tool != self.data.action_tool:
            raise ValueError("That option isn't available for this record.")
        if self.state.completed:
            raise ValueError("This request has already been processed.")
        self._check_args(args)
        self.state.completed = True
        self.state.amount = self.data.amount
        return self._log(tool, {"reference": reference, **args}, self.data.result_text)
