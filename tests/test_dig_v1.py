"""ExcavatorDig-v1: potential-based shaping on top of an unchanged v0."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from iron2field import registry
from iron2field.envs.excavator_dig import DigEnvConfig, DigEnvConfigV1
from iron2field.policies import build
from iron2field.records import config_hash
from iron2field.rollout import run_episodes
from iron2field.tasks.dig import ShapingParams

BASELINE = Path(__file__).parent.parent / "reports/baselines/2026-12-10"


def test_v0_config_hash_matches_committed_baselines() -> None:
    record = json.loads((BASELINE / "ExcavatorDig-v0_scripted_s1000.json").read_text())
    assert config_hash(DigEnvConfig()) == record["provenance"]["config_sha256"]
    assert config_hash(DigEnvConfigV1()) != config_hash(DigEnvConfig())


def test_v0_has_no_shaping_term() -> None:
    env = registry.make("ExcavatorDig-v0", num_envs=4)
    env.reset(seed=0)
    *_, info = env.step(torch.zeros(4, 4))
    assert "shaping" not in info["reward_terms"]


def test_shaping_telescopes_over_an_episode_that_fills_the_bucket() -> None:
    # With gamma = 1 the shaping sum over a whole episode is phi(end) - phi(start),
    # and phi(end) = 0 at the time limit, so it equals minus the start potential.
    env = registry.make("ExcavatorDig-v1", num_envs=8,
                        shaping=ShapingParams(gamma=1.0))
    policy = build("scripted", env)
    obs, _ = env.reset(seed=11)
    start_phi = env.phi.clone()
    total = torch.zeros(8)
    peak = torch.zeros(8)
    for _ in range(env.max_steps):
        obs, _, _, truncated, info = env.step(policy.act(obs))
        total += info["reward_terms"]["shaping"]
        peak = torch.maximum(peak, env.phi)
    assert bool(truncated.all())
    assert float(peak.max()) > 1.0  # the bucket filled and moved
    assert torch.allclose(total, -start_phi, atol=1e-4)


def test_after_reset_phi_is_the_start_potential() -> None:
    env = registry.make("ExcavatorDig-v1", num_envs=4, episode_seconds=0.2)
    env.reset(seed=0)
    for _ in range(env.max_steps):
        env.step(torch.ones(4, 4))
    assert env.potential is not None
    assert torch.allclose(env.phi, env.potential(env.state))


def test_v1_matches_v0_on_everything_but_reward() -> None:
    out = {}
    for task in ("ExcavatorDig-v0", "ExcavatorDig-v1"):
        env = registry.make(task, num_envs=16)
        out[task] = run_episodes(env, build("scripted", env), 1, 1000)["episodes"]
    for key in ("delivered", "spilled", "violation_steps", "truck_contacts", "return"):
        assert torch.equal(out["ExcavatorDig-v0"][key], out["ExcavatorDig-v1"][key]), key


def test_full_bucket_pays_less_held_than_delivered() -> None:
    p = ShapingParams()
    assert p.w_fill + p.w_carry < 10.0  # w_productivity * bucket_capacity in v0
    assert p.gamma == pytest.approx(0.995)
