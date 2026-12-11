"""Action hold: the learner decides every ``k`` control steps; the task is unchanged.

The environment still steps at its own rate and scores every step. A learner
that holds each action for ``k`` steps sees one transition per decision, with
reward ``sum_i gamma^i r_i`` over the held steps and discount ``gamma^k``
between decisions, so its discounted return is the same quantity as a
per-step learner's and potential-based shaping stays policy-invariant.
Episode limits are multiples of ``k`` and staggering keeps step counts on
hold boundaries, so an episode always ends on the last held step.
"""

from __future__ import annotations

from typing import Any

import torch

from iron2field.envs.excavator_dig import ExcavatorDigEnv


class ActionHold:
    """Vector environment view that repeats each action ``k`` steps."""

    def __init__(self, env: ExcavatorDigEnv, k: int, gamma: float) -> None:
        """Wrap ``env``; ``gamma`` is the per-step discount used inside a hold."""
        if env.max_steps % k:
            raise ValueError(f"episode length {env.max_steps} is not a multiple of {k}")
        self.env, self.k, self.gamma = env, k, gamma
        self.num_envs = env.num_envs
        self.device = env.device
        self.observation_shape = env.observation_shape
        self.action_shape = env.action_shape
        self.max_steps = env.max_steps // k

    def reset(self, seed: int | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
        """Reset the wrapped environment."""
        return self.env.reset(seed=seed)

    def stagger_episodes(self, generator: torch.Generator) -> torch.Tensor:
        """Spread episode phase in whole holds."""
        offset = torch.randint(0, self.max_steps, (self.num_envs,), generator=generator)
        self.env.step_count = (offset * self.k).to(self.device)
        return self.env._observe()

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                  torch.Tensor, dict[str, Any]]:
        """Apply ``action`` for ``k`` steps; return the discounted reward sum."""
        total = torch.zeros(self.num_envs, device=self.device)
        weight = 1.0
        merged: dict[str, Any] = {}
        for i in range(self.k):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total += weight * reward
            weight *= self.gamma
            if "final_index" in info:
                if i != self.k - 1:
                    raise RuntimeError("an episode ended inside a hold")
                merged = info
        return obs, total, terminated, truncated, merged
