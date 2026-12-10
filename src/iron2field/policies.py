"""Reference policies that need no training: zero, random and scripted.

Each policy is a callable from the environment state to a ``(num_envs, 4)``
action tensor, with an optional ``reset_idx`` hook for stateful policies.
Learned policies implement the same protocol.
"""

from __future__ import annotations

from typing import Protocol

import torch

from iron2field.envs.excavator_dig import ACT_DIM, ExcavatorDigEnv
from iron2field.scripted import ScriptedDigger


class Policy(Protocol):
    """Maps the current environment state to actions."""

    def act(self) -> torch.Tensor:
        """Return a ``(num_envs, ACT_DIM)`` action tensor in [-1, 1]."""
        ...

    def reset_idx(self, idx: torch.Tensor) -> None:
        """Clear per-environment state for environments that were reset."""
        ...


class ZeroPolicy:
    """Holds every valve closed: the do-nothing floor."""

    def __init__(self, env: ExcavatorDigEnv) -> None:
        """Bind to an environment."""
        self.env = env

    def act(self) -> torch.Tensor:
        """All-zero spool commands."""
        return torch.zeros(self.env.num_envs, ACT_DIM, device=self.env.device)

    def reset_idx(self, idx: torch.Tensor) -> None:
        """Stateless."""


class RandomPolicy:
    """Uniform random spool commands from a seeded generator."""

    def __init__(self, env: ExcavatorDigEnv, seed: int = 0) -> None:
        """Bind to an environment with its own generator."""
        self.env = env
        self.generator = torch.Generator(device=env.device).manual_seed(seed)

    def act(self) -> torch.Tensor:
        """Uniform commands in [-1, 1]."""
        u = torch.rand(self.env.num_envs, ACT_DIM, generator=self.generator,
                       device=self.env.device)
        return 2.0 * u - 1.0

    def reset_idx(self, idx: torch.Tensor) -> None:
        """Stateless."""


def build(name: str, env: ExcavatorDigEnv, seed: int = 0) -> Policy:
    """Build a reference policy by name: ``zero``, ``random`` or ``scripted``."""
    if name == "zero":
        return ZeroPolicy(env)
    if name == "random":
        return RandomPolicy(env, seed)
    if name == "scripted":
        return ScriptedDigger(env)
    raise KeyError(f"unknown policy {name!r}; choose zero, random or scripted")
