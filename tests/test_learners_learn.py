"""Positive control: both learners must improve on a small dense-reward task.

A failure to learn on ``ExcavatorDig-v0`` only means something if the same
``ppo.train`` and ``sac.train`` do learn where the signal is easy. The task
here is a batched point that must be steered onto a random target: reward is
minus the distance, observations are the offset and the elapsed fraction, and
episodes end at a fixed time limit with in-place reset, the same interface
and contracts as the dig environment.
"""

from __future__ import annotations

from typing import Any

import torch

from iron2field.algos import ppo, sac
from iron2field.algos.common import DeterministicPolicy


class ReachEnv:
    """Steer a 2-D point onto a target; reward is minus the distance."""

    def __init__(self, num_envs: int, max_steps: int = 20) -> None:
        """Build ``num_envs`` points on the CPU."""
        self.num_envs = num_envs
        self.device = torch.device("cpu")
        self.max_steps = max_steps
        self.observation_shape = (3,)
        self.action_shape = (2,)
        self.generator = torch.Generator()
        self.pos = torch.zeros(num_envs, 2)
        self.target = torch.zeros(num_envs, 2)
        self.step_count = torch.zeros(num_envs, dtype=torch.long)
        self.ret = torch.zeros(num_envs)

    def _reset_idx(self, idx: torch.Tensor) -> None:
        n = int(idx.numel())
        self.pos[idx] = 0.0
        self.target[idx] = torch.rand(n, 2, generator=self.generator) * 2 - 1
        self.step_count[idx] = 0
        self.ret[idx] = 0.0

    def _observe(self) -> torch.Tensor:
        frac = self.step_count.float().unsqueeze(-1) / self.max_steps
        return torch.cat([self.target - self.pos, frac], dim=-1)

    def reset(self, seed: int | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
        """Reset every point; a seed fixes the targets."""
        if seed is not None:
            self.generator.manual_seed(seed)
        self._reset_idx(torch.arange(self.num_envs))
        return self._observe(), {}

    def stagger_episodes(self, generator: torch.Generator) -> torch.Tensor:
        """Spread episode phase, as the dig environment does."""
        self.step_count = torch.randint(0, self.max_steps, (self.num_envs,),
                                        generator=generator)
        return self._observe()

    def step(self, action: torch.Tensor) -> Any:
        """Move each point; finished episodes reset in place."""
        self.pos += 0.2 * action.clamp(-1, 1)
        reward = -(self.target - self.pos).norm(dim=-1)
        self.ret += reward
        self.step_count += 1
        truncated = self.step_count >= self.max_steps
        info: dict[str, Any] = {}
        idx = truncated.nonzero().squeeze(-1)
        if idx.numel():
            info["final_episode"] = {"delivered": self.ret[idx].clone()}
            info["final_obs"] = self._observe()[idx]
            info["final_index"] = idx
            self._reset_idx(idx)
        return self._observe(), reward, torch.zeros_like(truncated), truncated, info


def mean_return(agent: Any, seed: int = 99) -> float:
    env = ReachEnv(256)
    policy = DeterministicPolicy(agent)
    obs, _ = env.reset(seed=seed)
    total = torch.zeros(256)
    for _ in range(env.max_steps):
        obs, reward, *_ = env.step(policy.act(obs))
        total += reward
    return total.mean().item()


def test_ppo_learns_to_reach() -> None:
    torch.set_num_threads(1)
    settings = ppo.PPOSettings(steps_per_env=20, hidden=(32, 32), lr=3e-3,
                               init_log_std=-0.5)
    untrained = ppo.train(ReachEnv(64), settings, 0, seed=0)  # type: ignore[arg-type]
    trained = ppo.train(ReachEnv(64), settings, 60_000, seed=0)  # type: ignore[arg-type]
    before, after = mean_return(untrained), mean_return(trained)
    assert after > 0.25 * before, (before, after)  # returns are negative: 4x closer


def test_sac_learns_to_reach() -> None:
    torch.set_num_threads(1)
    settings = sac.SACSettings(hidden=(32, 32), lr=3e-3, buffer_size=50_000,
                               batch_size=256, random_steps=2_000, target_entropy=-2.0,
                               gamma=0.9)
    untrained = sac.train(ReachEnv(32), settings, 0, seed=0)  # type: ignore[arg-type]
    trained = sac.train(ReachEnv(32), settings, 20_000, seed=0)  # type: ignore[arg-type]
    before, after = mean_return(untrained), mean_return(trained)
    assert after > 0.25 * before, (before, after)
