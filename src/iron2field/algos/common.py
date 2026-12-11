"""Pieces both learners share: observation normalizer, MLPs, the eval policy.

A learner's agent is an ``nn.Module`` holding a ``RunningNorm`` named
``norm`` and a ``mean_action(obs)`` method that takes raw observations, so
the normalizer statistics travel with the checkpoint and are frozen when
the agent is evaluated.
"""

from __future__ import annotations

from typing import Protocol

import torch
from torch import nn


class RunningNorm(nn.Module):
    """Running mean and variance of observations (parallel Welford update).

    Statistics are kept in float64, so they stay exact over 1e8 samples;
    ``forward`` returns float32, clipped to ``[-clip, clip]``.
    """

    mean: torch.Tensor
    var: torch.Tensor
    count: torch.Tensor

    def __init__(self, dim: int, clip: float = 10.0) -> None:
        """Start from mean 0 and variance 1 with a negligible count."""
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float64))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float64))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float64))
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Fold a batch of observations, shape ``(..., dim)``, into the stats."""
        batch = x.reshape(-1, x.shape[-1]).double()
        n = batch.shape[0]
        b_mean = batch.mean(dim=0)
        b_var = batch.var(dim=0, unbiased=False)
        total = self.count + n
        delta = b_mean - self.mean
        self.mean += delta * n / total
        m2 = self.var * self.count + b_var * n + delta.square() * self.count * n / total
        self.var = m2 / total
        self.count = total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize with the current statistics."""
        mean = self.mean.to(x.dtype)
        std = torch.sqrt(self.var.to(x.dtype) + 1e-8)
        return ((x - mean) / std).clamp(-self.clip, self.clip)


def mlp(inputs: int, outputs: int, hidden: tuple[int, ...]) -> nn.Sequential:
    """Fully connected network with ELU between layers and a linear output."""
    layers: list[nn.Module] = []
    width = inputs
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ELU()]
        width = h
    layers.append(nn.Linear(width, outputs))
    return nn.Sequential(*layers)


class Agent(Protocol):
    """What evaluation needs from a trained agent."""

    def mean_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action for raw observations."""
        ...


class DeterministicPolicy:
    """A trained agent as a ``Policy``: mean action, clipped to [-1, 1]."""

    def __init__(self, agent: Agent) -> None:
        """Wrap ``agent``; its normalizer is not updated while acting.

        An agent trained with ``action_hold = k`` decides every ``k`` steps
        of each episode and repeats its action in between, as in training.
        """
        self.agent = agent
        self.hold = int(getattr(agent, "action_hold", 1))
        self.count: torch.Tensor | None = None
        self.last: torch.Tensor | None = None

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """Mean action for each environment, held for ``hold`` steps."""
        if self.hold == 1:
            return self.agent.mean_action(obs).clamp(-1.0, 1.0)
        n = obs.shape[0]
        if self.count is None or self.count.shape[0] != n:
            self.count = torch.zeros(n, dtype=torch.long, device=obs.device)
            self.last = torch.zeros(n, 4, device=obs.device)
        new = self.agent.mean_action(obs).clamp(-1.0, 1.0)
        assert self.last is not None
        decide = (self.count % self.hold) == 0
        self.last = torch.where(decide.unsqueeze(-1), new, self.last)
        self.count += 1
        return self.last

    def reset_idx(self, idx: torch.Tensor) -> None:
        """Start a new hold cycle for environments that were reset."""
        if self.count is not None:
            self.count[idx] = 0
