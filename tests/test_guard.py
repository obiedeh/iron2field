"""The machine-side exclusion guard of ExcavatorDig-v2."""

from __future__ import annotations

import dataclasses

import torch

from iron2field import registry
from iron2field.envs.excavator_dig import DigEnvConfig, DigEnvConfigV1, DigEnvConfigV2
from iron2field.policies import build
from iron2field.records import config_hash
from iron2field.rollout import run_episodes
from iron2field.tasks.dig import DigTaskParams

ALWAYS = DigTaskParams(person_probability=1.0)


def test_random_commands_never_enter_the_zone() -> None:
    torch.set_num_threads(2)
    env = registry.make("ExcavatorDig-v2", num_envs=128, task=ALWAYS)
    out = run_episodes(env, build("random", env, seed=3), 1, seed=11)
    assert float(out["episodes"]["violation_steps"].sum()) == 0.0


def test_the_scripted_cycle_is_held_back_instead_of_entering() -> None:
    torch.set_num_threads(2)
    unguarded = registry.make("ExcavatorDig-v1", num_envs=128, task=ALWAYS)
    guarded = registry.make("ExcavatorDig-v2", num_envs=128, task=ALWAYS)
    before = run_episodes(unguarded, build("scripted", unguarded), 1, seed=11)["episodes"]
    after = run_episodes(guarded, build("scripted", guarded), 1, seed=11)["episodes"]
    assert float(before["violation_steps"].sum()) > 0  # the cycle ignores the person
    assert float(after["violation_steps"].sum()) == 0.0
    assert float(after["guard_steps"].sum()) > 0
    assert float(before["guard_steps"].sum()) == 0.0  # unguarded versions count nothing


def test_no_start_pose_is_near_the_zone() -> None:
    env = registry.make("ExcavatorDig-v2", num_envs=4096, task=ALWAYS)
    env.reset(seed=5)
    assert env.guard is not None
    clearance = env.guard.clearance(env.state, env.scenario)
    present = env.scenario.person_present
    assert bool((clearance[present] >= DigEnvConfigV2().start_clearance).all())
    assert float(present.float().mean()) > 0.99  # redraws, not removals


def test_without_a_person_the_guard_passes_commands_through() -> None:
    env = registry.make("ExcavatorDig-v2", num_envs=32,
                        task=DigTaskParams(person_probability=0.0))
    env.reset(seed=2)
    assert env.guard is not None
    command = torch.rand(32, 4) * 2 - 1
    out, braked = env.guard.filter(env.state, command, env.params, env.scenario)
    assert torch.equal(out, command)
    assert not bool(braked.any())


def test_earlier_versions_and_their_hashes_are_unchanged() -> None:
    assert registry.make("ExcavatorDig-v1", num_envs=1).guard is None
    v1, v2 = DigEnvConfigV1(), DigEnvConfigV2()
    assert config_hash(v2) != config_hash(v1)
    assert {f.name for f in dataclasses.fields(DigEnvConfig)} == {
        "dt", "episode_seconds", "machine", "site", "task"}
