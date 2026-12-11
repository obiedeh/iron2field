"""Soft actor-critic for batched tensor environments, replay kept on the device.

Settings default to ``docs/experiments/ppo_vs_sac_v0.md``. Details fixed for
this implementation:

* the end of an episode, ``terminated | truncated``, ends the return, so a
  transition that ends an episode is stored with ``done = 1``;
* its stored next observation is the episode's last one,
  ``info["final_obs"]``, never the first observation of the episode that
  replaced it in place (unused while ``done`` masks it, but kept correct);
* replay holds raw observations; they are normalized when sampled, with the
  running statistics of that moment;
* the first ``random_steps`` environment steps use uniform random actions and
  no gradient updates; updates start once that phase ends;
* the entropy weight starts at ``init_alpha`` and is tuned toward
  ``target_entropy``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from iron2field.algos.common import RunningNorm, mlp
from iron2field.algos.hold import ActionHold
from iron2field.envs.excavator_dig import ExcavatorDigEnv

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


@dataclass(frozen=True)
class SACSettings:
    """SAC settings; defaults are the protocol's."""

    gamma: float = 0.995
    tau: float = 0.005
    lr: float = 3e-4
    target_entropy: float = -4.0
    init_alpha: float = 1.0
    buffer_size: int = 10_000_000
    batch_size: int = 8192
    updates_per_step: int = 2
    random_steps: int = 1_000_000
    hidden: tuple[int, ...] = (256, 256)
    action_hold: int = 1


class ReplayBuffer:
    """Ring buffer of transitions as preallocated device tensors."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int,
                 device: torch.device) -> None:
        """Allocate ``capacity`` transitions on ``device``."""
        self.capacity = capacity
        self.obs = torch.zeros(capacity, obs_dim, device=device)
        self.next_obs = torch.zeros(capacity, obs_dim, device=device)
        self.act = torch.zeros(capacity, act_dim, device=device)
        self.rew = torch.zeros(capacity, device=device)
        self.done = torch.zeros(capacity, device=device)
        self.pos = 0
        self.size = 0

    def add(self, obs: torch.Tensor, act: torch.Tensor, rew: torch.Tensor,
            next_obs: torch.Tensor, done: torch.Tensor) -> None:
        """Append a batch of transitions, overwriting the oldest when full."""
        n = obs.shape[0]
        idx = (self.pos + torch.arange(n, device=obs.device)) % self.capacity
        self.obs[idx] = obs
        self.act[idx] = act
        self.rew[idx] = rew
        self.next_obs[idx] = next_obs
        self.done[idx] = done
        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch: int) -> tuple[torch.Tensor, ...]:
        """Uniformly sample ``batch`` stored transitions."""
        idx = torch.randint(0, self.size, (batch,), device=self.obs.device)
        return (self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx],
                self.done[idx])


class SACAgent(nn.Module):
    """Tanh-squashed Gaussian actor, twin Q critics with targets, entropy weight."""

    def __init__(self, obs_dim: int, act_dim: int, settings: SACSettings) -> None:
        """Build networks of the configured width."""
        super().__init__()
        self.act_dim = act_dim
        self.action_hold = settings.action_hold
        self.norm = RunningNorm(obs_dim)
        self.actor = mlp(obs_dim, 2 * act_dim, settings.hidden)
        self.q1 = mlp(obs_dim + act_dim, 1, settings.hidden)
        self.q2 = mlp(obs_dim + act_dim, 1, settings.hidden)
        self.q1_target = copy.deepcopy(self.q1).requires_grad_(False)
        self.q2_target = copy.deepcopy(self.q2).requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(settings.init_alpha)))

    def sample(self, obs_n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reparameterized action in (-1, 1) and its log-probability."""
        out: torch.Tensor = self.actor(obs_n)
        mean, log_std = out[..., :self.act_dim], out[..., self.act_dim:]
        std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp()
        u = mean + std * torch.randn_like(mean)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mean) / std).square() - std.log()
                - 0.5 * math.log(2 * math.pi)).sum(-1)
        logp = logp - torch.log1p(-a.square() + 1e-6).sum(-1)
        return a, logp

    def q(self, obs_n: torch.Tensor, act: torch.Tensor,
          target: bool = False) -> torch.Tensor:
        """Minimum of the twin critics (or of their targets)."""
        x = torch.cat([obs_n, act], dim=-1)
        q1, q2 = (self.q1_target, self.q2_target) if target else (self.q1, self.q2)
        a: torch.Tensor = q1(x)
        b: torch.Tensor = q2(x)
        return torch.minimum(a, b).squeeze(-1)

    def mean_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action for raw observations: tanh of the mean."""
        out: torch.Tensor = self.actor(self.norm(obs))
        return torch.tanh(out[..., :self.act_dim])


Progress = Callable[[int, nn.Module, dict[str, float]], None]


def stored_next_obs(next_obs: torch.Tensor, info: dict[str, Any]) -> torch.Tensor:
    """Next observations to store: the final one for rows that just ended."""
    if "final_index" not in info:
        return next_obs
    out = next_obs.clone()
    out[info["final_index"]] = info["final_obs"]
    return out


def update(agent: SACAgent, buffer: ReplayBuffer, settings: SACSettings,
           q_opt: torch.optim.Optimizer, pi_opt: torch.optim.Optimizer,
           alpha_opt: torch.optim.Optimizer) -> dict[str, float]:
    """One gradient step for critics, actor and entropy weight."""
    obs, act, rew, next_obs, done = buffer.sample(settings.batch_size)
    obs_n, next_n = agent.norm(obs), agent.norm(next_obs)
    alpha = agent.log_alpha.exp().detach()
    with torch.no_grad():
        next_a, next_logp = agent.sample(next_n)
        gamma = settings.gamma ** settings.action_hold
        target = rew + gamma * (1.0 - done) * (
            agent.q(next_n, next_a, target=True) - alpha * next_logp)
    x = torch.cat([obs_n, act], dim=-1)
    q_loss = ((agent.q1(x).squeeze(-1) - target).square().mean()
              + (agent.q2(x).squeeze(-1) - target).square().mean())
    q_opt.zero_grad(set_to_none=True)
    torch.autograd.backward(q_loss)
    q_opt.step()

    a, logp = agent.sample(obs_n)
    pi_loss = (alpha * logp - agent.q(obs_n, a)).mean()
    pi_opt.zero_grad(set_to_none=True)
    torch.autograd.backward(pi_loss)
    pi_opt.step()

    alpha_loss = -(agent.log_alpha * (logp.detach() + settings.target_entropy)).mean()
    alpha_opt.zero_grad(set_to_none=True)
    torch.autograd.backward(alpha_loss)
    alpha_opt.step()

    with torch.no_grad():
        for net, tgt in ((agent.q1, agent.q1_target), (agent.q2, agent.q2_target)):
            for p, p_t in zip(net.parameters(), tgt.parameters(), strict=True):
                p_t.lerp_(p, settings.tau)
    return {"q_loss": q_loss.item(), "pi_loss": pi_loss.item(),
            "alpha": alpha.item(), "entropy": -logp.mean().item()}


def train(env: ExcavatorDigEnv, settings: SACSettings, env_steps: int, seed: int,
          on_update: Progress | None = None, progress_every: int = 50) -> SACAgent:
    """Train for at least ``env_steps`` environment steps; return the agent.

    ``on_update(steps_so_far, agent, stats)`` runs every ``progress_every``
    vector steps and after the last one.
    """
    torch.manual_seed(seed)
    k = settings.action_hold
    if k > 1:
        env = ActionHold(env, k, settings.gamma)  # type: ignore[assignment]
    device = env.device
    n = env.num_envs
    obs_dim, act_dim = env.observation_shape[0], env.action_shape[0]
    agent = SACAgent(obs_dim, act_dim, settings).to(device)
    q_opt = torch.optim.Adam([*agent.q1.parameters(), *agent.q2.parameters()],
                             lr=settings.lr)
    pi_opt = torch.optim.Adam(agent.actor.parameters(), lr=settings.lr)
    alpha_opt = torch.optim.Adam([agent.log_alpha], lr=settings.lr)
    buffer = ReplayBuffer(settings.buffer_size, obs_dim, act_dim, device)

    obs, _ = env.reset(seed=seed)
    obs = env.stagger_episodes(torch.Generator().manual_seed(seed))
    vector_steps = math.ceil(env_steps / (n * k))
    steps = 0
    stats: dict[str, float] = {}
    finished: list[torch.Tensor] = []
    for i in range(vector_steps):
        with torch.no_grad():
            agent.norm.update(obs)
            if steps < settings.random_steps:
                action = 2.0 * torch.rand(n, act_dim, device=device) - 1.0
            else:
                action, _ = agent.sample(agent.norm(obs))
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = (terminated | truncated).float()
            buffer.add(obs, action, reward, stored_next_obs(next_obs, info), done)
            if "final_episode" in info:
                finished.append(info["final_episode"]["delivered"])
        obs = next_obs
        steps += n * k
        if steps > settings.random_steps and buffer.size >= settings.batch_size:
            for _ in range(settings.updates_per_step):
                stats = update(agent, buffer, settings, q_opt, pi_opt, alpha_opt)
        if on_update is not None and ((i + 1) % progress_every == 0
                                      or i == vector_steps - 1):
            report = dict(stats)
            report["train_delivered"] = (torch.cat(finished).mean().item()
                                         if finished else math.nan)
            finished = []
            on_update(steps, agent, report)
    return agent
