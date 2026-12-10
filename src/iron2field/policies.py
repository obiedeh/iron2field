"""Reference policies that need no training: zero, random and scripted.

Every controller, scripted, planning or learned, implements ``Policy``: it
maps the observation to a ``(num_envs, 4)`` action and has a ``reset_idx``
hook for per-environment state. A policy never reads the simulator's state.
"""

from __future__ import annotations

from typing import Protocol

import torch

from iron2field.control.scripted import ScriptedDigger
from iron2field.envs.excavator_dig import ExcavatorDigEnv
from iron2field.tasks.dig import ACT_DIM


class Policy(Protocol):
    """Maps the current environment state to actions."""

    def act(self, obs: torch.Tensor) -> torch.Tensor:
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

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """All-zero spool commands."""
        return torch.zeros(self.env.num_envs, ACT_DIM, device=self.env.device)

    def reset_idx(self, idx: torch.Tensor) -> None:
        """Stateless."""


class RandomPolicy:
    """Uniform random spool commands from a seeded generator."""

    def __init__(self, env: ExcavatorDigEnv, seed: int = 0) -> None:
        """Bind to an environment with its own CPU generator.

        Drawing on the CPU gives the same actions for a seed on every device.
        """
        self.env = env
        self.generator = torch.Generator().manual_seed(seed)

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """Uniform commands in [-1, 1]."""
        u = torch.rand(self.env.num_envs, ACT_DIM, generator=self.generator).to(
            self.env.device)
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
        return ScriptedDigger(env.num_envs, env.cfg.machine, env.cfg.site, env.device)
    raise KeyError(f"unknown policy {name!r}; choose zero, random or scripted")
