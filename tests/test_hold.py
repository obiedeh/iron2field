"""Action hold and the phase-stratified start curriculum."""

from __future__ import annotations

import pytest
import torch

from iron2field import registry
from iron2field.algos import ppo
from iron2field.algos.common import DeterministicPolicy
from iron2field.algos.curriculum import StartCurriculum, StartStateBank
from iron2field.algos.hold import ActionHold


def test_hold_reward_is_the_discounted_sum_of_per_step_rewards() -> None:
    gamma = 0.9
    plain = registry.make("ExcavatorDig-v1", num_envs=16)
    held = ActionHold(registry.make("ExcavatorDig-v1", num_envs=16), k=3, gamma=gamma)
    plain.reset(seed=4)
    held.reset(seed=4)
    action = torch.full((16, 4), 0.3)
    expected = torch.zeros(16)
    for i in range(3):
        _, reward, *_ = plain.step(action)
        expected += gamma**i * reward
    _, total, *_ = held.step(action)
    assert torch.allclose(total, expected, atol=1e-5)
    assert held.max_steps * 3 == plain.max_steps


def test_hold_episodes_end_on_a_hold_boundary_after_staggering() -> None:
    held = ActionHold(registry.make("ExcavatorDig-v1", num_envs=32), k=5, gamma=0.995)
    held.reset(seed=0)
    held.stagger_episodes(torch.Generator().manual_seed(0))
    assert bool((held.env.step_count % 5 == 0).all())
    ended = 0
    for _ in range(held.max_steps):
        *_, info = held.step(torch.zeros(32, 4))  # raises if an episode ends mid-hold
        if "final_index" in info:
            ended += len(info["final_index"])
    assert ended >= 32


def test_hold_refuses_an_episode_length_that_is_not_a_multiple() -> None:
    env = registry.make("ExcavatorDig-v1", num_envs=2)
    with pytest.raises(ValueError):
        ActionHold(env, k=7 if env.max_steps % 7 else 11, gamma=0.99)


def test_deterministic_policy_repeats_each_decision_k_times() -> None:
    env = registry.make("ExcavatorDig-v1", num_envs=8)
    settings = ppo.PPOSettings(squash=True, action_hold=4)
    agent = ppo.train(env, settings, 0, seed=0)
    policy = DeterministicPolicy(agent)
    assert policy.hold == 4
    obs, _ = env.reset(seed=1)
    first = policy.act(obs)
    for _ in range(3):
        obs, *_ = env.step(first)
        assert torch.equal(policy.act(obs), first)


def test_ppo_counts_env_steps_not_decisions_under_hold() -> None:
    env = registry.make("ExcavatorDig-v1", num_envs=64)
    settings = ppo.PPOSettings(squash=True, action_hold=5, steps_per_env=4)
    seen: list[int] = []
    ppo.train(env, settings, 64 * 4 * 5 * 2, seed=0,
              on_update=lambda steps, agent, stats: seen.append(steps))
    assert seen == [64 * 4 * 5, 64 * 4 * 5 * 2]  # two updates, not ten


def test_stratified_curriculum_draws_every_phase_about_evenly() -> None:
    bank = StartStateBank.from_scripted("ExcavatorDig-v1", num_envs=4, seed=3000,
                                        device="cpu")
    assert bank.phase is not None and len(bank.phase) == len(bank)
    curriculum = StartCurriculum(bank, probability=1.0, seed=0, stratify=True)
    picks = curriculum.pick(6000)
    phases = bank.phase[picks]
    present = sorted(set(bank.phase.tolist()))
    counts = torch.tensor([int((phases == p).sum()) for p in present], dtype=torch.float32)
    assert len(present) > 2
    assert float(counts.min()) > 0.6 * float(counts.mean())
