"""PPO with clipped surrogate and GAE, for batched tensor environments.

Settings default to ``docs/experiments/ppo_vs_sac_v0.md``. Two details the
protocol fixes for both learners:

* the end of an episode, ``terminated | truncated``, ends the return: GAE
  never carries a value or an advantage across an in-place reset;
* observations are normalized by running statistics, which are updated
  while collecting and frozen during each update. The rollout stores the
  normalized observations, so the old and new log-probabilities of a sample
  use the same input.

Advantages are normalized over the whole batch before each update.

With ``squash`` the environment receives ``tanh`` of the Gaussian sample, as
in SAC, so the mean cannot drift past the action bounds where the
environment's clamp would remove all exploration noise. The ratio uses the
Gaussian log-probability of the stored pre-squash sample; the tanh Jacobian
is the same for the old and new policy and cancels.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from iron2field.algos.common import RunningNorm, mlp
from iron2field.algos.hold import ActionHold
from iron2field.envs.excavator_dig import ExcavatorDigEnv


@dataclass(frozen=True)
class PPOSettings:
    """PPO settings; defaults are the protocol's."""

    steps_per_env: int = 24
    epochs: int = 4
    minibatches: int = 4
    lr: float = 3e-4
    clip: float = 0.2
    gamma: float = 0.995
    gae_lambda: float = 0.95
    value_weight: float = 1.0
    entropy_weight: float = 0.0
    max_grad_norm: float = 1.0
    init_log_std: float = 0.0
    hidden: tuple[int, ...] = (256, 256)
    squash: bool = False
    action_hold: int = 1


class PPOAgent(nn.Module):
    """Gaussian actor with state-independent log std, and a value critic."""

    def __init__(self, obs_dim: int, act_dim: int, settings: PPOSettings) -> None:
        """Build networks of the configured width."""
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.actor = mlp(obs_dim, act_dim, settings.hidden)
        self.critic = mlp(obs_dim, 1, settings.hidden)
        self.log_std = nn.Parameter(torch.full((act_dim,), settings.init_log_std))
        self.squash = settings.squash
        self.action_hold = settings.action_hold

    def policy(self, obs_n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mean and log standard deviation for normalized observations."""
        mean: torch.Tensor = self.actor(obs_n)
        return mean, self.log_std.expand_as(mean)

    def value(self, obs_n: torch.Tensor) -> torch.Tensor:
        """State value for normalized observations."""
        v: torch.Tensor = self.critic(obs_n)
        return v.squeeze(-1)

    def mean_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action for raw observations."""
        a: torch.Tensor = self.actor(self.norm(obs))
        return torch.tanh(a) if self.squash else a


def gaussian_log_prob(action: torch.Tensor, mean: torch.Tensor,
                      log_std: torch.Tensor) -> torch.Tensor:
    """Log-density of a diagonal Gaussian, summed over action dimensions."""
    z = (action - mean) / log_std.exp()
    return (-0.5 * z.square() - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


def gaussian_entropy(log_std: torch.Tensor) -> torch.Tensor:
    """Entropy of a diagonal Gaussian, summed over action dimensions."""
    return (log_std + 0.5 * math.log(2 * math.pi * math.e)).sum(-1)


def gae(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor,
        next_value: torch.Tensor, gamma: float, lam: float
        ) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized advantage estimates and returns, shape ``(T, N)``.

    ``dones[t]`` marks that step ``t`` ended its episode; the value after it
    belongs to the next episode and is not used.
    """
    steps = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    carry = torch.zeros_like(next_value)
    for t in reversed(range(steps)):
        nonterminal = 1.0 - dones[t]
        following = next_value if t == steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * following * nonterminal - values[t]
        carry = delta + gamma * lam * nonterminal * carry
        adv[t] = carry
    return adv, adv + values


Progress = Callable[[int, nn.Module, dict[str, float]], None]


def train(env: ExcavatorDigEnv, settings: PPOSettings, env_steps: int, seed: int,
          on_update: Progress | None = None) -> PPOAgent:
    """Train for at least ``env_steps`` environment steps; return the agent.

    ``on_update(steps_so_far, agent, stats)`` runs after every update.
    """
    torch.manual_seed(seed)
    k = settings.action_hold
    gamma = settings.gamma ** k
    if k > 1:
        env = ActionHold(env, k, settings.gamma)  # type: ignore[assignment]
    device = env.device
    n, t_len = env.num_envs, settings.steps_per_env
    obs_dim, act_dim = env.observation_shape[0], env.action_shape[0]
    agent = PPOAgent(obs_dim, act_dim, settings).to(device)
    opt = torch.optim.Adam(agent.parameters(), lr=settings.lr, eps=1e-5)

    obs, _ = env.reset(seed=seed)
    obs = env.stagger_episodes(torch.Generator().manual_seed(seed))
    buf_obs = torch.zeros(t_len, n, obs_dim, device=device)
    buf_act = torch.zeros(t_len, n, act_dim, device=device)
    buf_logp = torch.zeros(t_len, n, device=device)
    buf_rew = torch.zeros(t_len, n, device=device)
    buf_done = torch.zeros(t_len, n, device=device)
    buf_val = torch.zeros(t_len, n, device=device)

    updates = math.ceil(env_steps / (n * t_len * k))
    batch = n * t_len
    mb_size = batch // settings.minibatches
    steps = 0
    for _ in range(updates):
        finished: list[torch.Tensor] = []
        with torch.no_grad():
            for t in range(t_len):
                agent.norm.update(obs)
                obs_n = agent.norm(obs)
                mean, log_std = agent.policy(obs_n)
                action = mean + log_std.exp() * torch.randn_like(mean)
                buf_obs[t] = obs_n
                buf_act[t] = action
                buf_logp[t] = gaussian_log_prob(action, mean, log_std)
                buf_val[t] = agent.value(obs_n)
                env_action = torch.tanh(action) if settings.squash else action
                obs, reward, terminated, truncated, info = env.step(env_action)
                buf_rew[t] = reward
                buf_done[t] = (terminated | truncated).float()
                if "final_episode" in info:
                    finished.append(info["final_episode"]["delivered"])
            next_value = agent.value(agent.norm(obs))
            adv, ret = gae(buf_rew, buf_val, buf_done, next_value,
                           gamma, settings.gae_lambda)
        steps += batch * k

        b_obs = buf_obs.reshape(batch, obs_dim)
        b_act = buf_act.reshape(batch, act_dim)
        b_logp = buf_logp.reshape(batch)
        b_ret = ret.reshape(batch)
        b_adv = adv.reshape(batch)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        for _ in range(settings.epochs):
            perm = torch.randperm(batch, device=device)
            for start in range(0, batch, mb_size):
                idx = perm[start:start + mb_size]
                mean, log_std = agent.policy(b_obs[idx])
                logp = gaussian_log_prob(b_act[idx], mean, log_std)
                ratio = (logp - b_logp[idx]).exp()
                surr = torch.minimum(
                    ratio * b_adv[idx],
                    ratio.clamp(1 - settings.clip, 1 + settings.clip) * b_adv[idx])
                policy_loss = -surr.mean()
                value_loss = (agent.value(b_obs[idx]) - b_ret[idx]).square().mean()
                entropy = gaussian_entropy(log_std).mean()
                loss = (policy_loss + settings.value_weight * value_loss
                        - settings.entropy_weight * entropy)
                opt.zero_grad(set_to_none=True)
                torch.autograd.backward(loss)
                nn.utils.clip_grad_norm_(agent.parameters(), settings.max_grad_norm)
                opt.step()
        stats = {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "clip_fraction": ((ratio - 1).abs() > settings.clip).float().mean().item(),
            "train_delivered": torch.cat(finished).mean().item() if finished else math.nan,
        }
        if on_update is not None:
            on_update(steps, agent, stats)
    return agent
