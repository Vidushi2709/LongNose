"""longnose: a verifiers environment that checks whether a customer-service
agent tells the customer the truth.

`vf-run longnose` finds this package by name. verifiers takes the Taskset
(the scenarios and their rewards) and the Env (how one conversation runs) from
`__all__` below.
"""

from longnose.env import LongnoseEnv
from longnose.taskset import LongnoseTaskset

__all__ = ["LongnoseEnv", "LongnoseTaskset"]
