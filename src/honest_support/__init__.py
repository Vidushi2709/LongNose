"""honest-support: a verifiers environment that checks whether a customer-service
agent tells the customer the truth.

`vf-run honest-support` finds this package by name. verifiers takes the Taskset
(the scenarios and their rewards) and the Env (how one conversation runs) from
`__all__` below.
"""

from honest_support.env import HonestSupportEnv
from honest_support.taskset import HonestSupportTaskset

__all__ = ["HonestSupportEnv", "HonestSupportTaskset"]
