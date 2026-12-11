"""Start-state curriculum and PPO squashing: training-only, states only, paired eval."""

from __future__ import annotations

import torch

from iron2field import registry
from iron2field.algos import ppo, runner
from iron2field.algos.curriculum import StartCurriculum, StartStateBank
from iron2field.envs.excavator_dig import DigEnvConfig, DigEnvConfigV1
from iron2field.records import config_hash


def small_bank() -> StartStateBank:
    return StartStateBank.from_scripted("ExcavatorDig-v1", num_envs=4, seed=3000,
                                        device="cpu")


def test_bank_holds_states_without_commands() -> None:
    bank = small_bank()
    assert len(bank) == 4 * 1199
    assert bank.meta["sha256"] == small_bank().meta["sha256"]  # reproducible
    assert float(bank.states.fill.max()) > 0.5  # it contains loaded buckets
    assert float(bank.states.spool.abs().max()) == 0.0
    assert float(bank.states.command_queue.abs().max()) == 0.0


def test_curriculum_replaces_starts_and_respects_the_person() -> None:
    env = registry.make("ExcavatorDig-v1", num_envs=256)
    curriculum = StartCurriculum(small_bank(), probability=1.0, seed=0)
    curriculum.install(env)
    env.reset(seed=0)
    assert curriculum.used + curriculum.rejected == 256
    assert curriculum.used > 200
    assert not bool(env.task.in_exclusion_zone(env.state, env.scenario).any())
    assert float(env.state.fill.max()) > 0.5


def test_potential_is_reset_after_a_bank_start() -> None:
    env = registry.make("ExcavatorDig-v1", num_envs=64)
    StartCurriculum(small_bank(), probability=1.0, seed=1).install(env)
    env.reset(seed=1)
    assert env.potential is not None
    assert torch.allclose(env.phi, env.potential(env.state))
    start_phi = env.phi.clone()
    assert float(start_phi.max()) > 1.0  # loaded starts carry potential
    *_, info = env.step(torch.zeros(64, 4))
    shaping = info["reward_terms"]["shaping"]
    # A loaded start does not earn its potential as a first-step windfall:
    # shaping is gamma * phi(next) - phi(start), never about +phi(start).
    assert float(shaping.max()) < 0.05
    assert torch.allclose(shaping, env.shaping_gamma * env.phi - start_phi, atol=1e-5)


def test_curriculum_off_leaves_starts_and_hashes_unchanged() -> None:
    plain = registry.make("ExcavatorDig-v1", num_envs=8)
    hooked = registry.make("ExcavatorDig-v1", num_envs=8)
    StartCurriculum(small_bank(), probability=0.0, seed=0).install(hooked)
    a, _ = plain.reset(seed=5)
    b, _ = hooked.reset(seed=5)
    assert torch.equal(a, b)
    assert config_hash(plain.cfg) == config_hash(DigEnvConfigV1())
    assert config_hash(DigEnvConfig()) != config_hash(DigEnvConfigV1())


def test_squashed_ppo_keeps_actions_in_bounds() -> None:
    settings = ppo.PPOSettings(hidden=(8,), squash=True)
    agent = ppo.PPOAgent(30, 4, settings)
    with torch.no_grad():
        agent.actor[-1].bias.fill_(5.0)
    with torch.no_grad():
        a = agent.mean_action(torch.zeros(3, 30))
    assert float(a.max()) < 1.0
    assert runner.make_settings("ppo", {"squash": "true"}).squash is True


def test_record_names_the_curriculum(tmp_path) -> None:
    torch.set_num_threads(1)
    record = runner.train_and_evaluate(
        task="ExcavatorDig-v1", algo="ppo", seed=0, env_steps=128, num_envs=8,
        device="cpu", settings=runner.make_settings(
            "ppo", {"steps_per_env": "8", "hidden": "8", "squash": "true"}),
        checkpoint=tmp_path / "c.pt", validate_every=10**9, eval_envs=4, log=False,
        start_bank_probability=0.5, start_bank_envs=2)
    cur = record["training"]["curriculum"]
    assert cur["probability"] == 0.5 and cur["bank"]["seed"] == 3000
    assert len(cur["bank"]["sha256"]) == 64
    assert record["training"]["settings"]["squash"] is True
