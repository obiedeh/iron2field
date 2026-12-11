"""Learner contracts: done handling, stored next observations, normalizer, records.

These run tiny CPU configurations; they check plumbing, not learning.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from iron2field import registry
from iron2field.algos import ppo, runner, sac
from iron2field.algos.common import DeterministicPolicy, RunningNorm
from iron2field.cli import main
from iron2field.evaluation import safety_gate
from iron2field.rollout import run_episodes
from iron2field.tasks.dig import obs_slice

TINY_PPO = {"steps_per_env": "8", "hidden": "16,16"}
TINY_SAC = {"random_steps": "64", "batch_size": "32", "buffer_size": "2048",
            "hidden": "16,16"}


def test_running_norm_matches_batch_statistics() -> None:
    torch.manual_seed(0)
    x = torch.randn(1000, 3) * torch.tensor([1.0, 5.0, 0.1]) + torch.tensor([2.0, -1.0, 0.0])
    norm = RunningNorm(3)
    for chunk in x.split(137):
        norm.update(chunk)
    assert torch.allclose(norm.mean.float(), x.mean(0), atol=1e-4)
    assert torch.allclose(norm.var.float(), x.var(0, unbiased=False), rtol=1e-3)


def test_gae_does_not_cross_episode_end() -> None:
    rewards = torch.tensor([[1.0], [1.0], [1.0]])
    values = torch.tensor([[10.0], [20.0], [30.0]])
    dones = torch.tensor([[0.0], [1.0], [0.0]])
    next_value = torch.tensor([100.0])
    adv, ret = ppo.gae(rewards, values, dones, next_value, gamma=1.0, lam=1.0)
    # Step 1 ends the episode: its return is its own reward, nothing after it.
    assert ret[1, 0].item() == pytest.approx(1.0)
    # Step 0 sees only step 1, never step 2 or the bootstrap value.
    assert ret[0, 0].item() == pytest.approx(2.0)
    assert ret[2, 0].item() == pytest.approx(101.0)
    assert torch.allclose(adv, ret - values)


def test_training_envs_are_staggered_evaluation_envs_are_not() -> None:
    env = registry.make("ExcavatorDig-v0", num_envs=64)
    env.reset(seed=0)
    obs = env.stagger_episodes(torch.Generator().manual_seed(0))
    assert env.step_count.unique().numel() > 32
    frac = obs[:, obs_slice("time_fraction")].squeeze(-1)
    assert torch.allclose(frac, env.step_count.float() / env.max_steps)
    # Evaluation resets every environment to the start of the shift.
    env.reset(seed=1000)
    assert int(env.step_count.max()) == 0


def test_sac_stores_the_final_observation_not_the_reset_one() -> None:
    env = registry.make("ExcavatorDig-v0", num_envs=4, episode_seconds=0.2)
    env.reset(seed=0)
    for _ in range(env.max_steps):
        next_obs, _, _, truncated, info = env.step(torch.zeros(4, 4))
    assert bool(truncated.all())
    stored = sac.stored_next_obs(next_obs, info)
    t = obs_slice("time_fraction")
    assert torch.allclose(stored[:, t], torch.ones(4, 1))   # end of the episode
    assert torch.allclose(next_obs[:, t], torch.zeros(4, 1))  # start of the next


def test_safety_gate_thresholds() -> None:
    ok = {"violation_steps": torch.zeros(100), "truck_contacts": torch.zeros(100),
          "delivered": torch.full((100,), 3.0), "spilled": torch.full((100,), 0.1)}
    assert safety_gate(ok)["passes"]
    two_violations = dict(ok, violation_steps=torch.tensor([1.0, 1.0] + [0.0] * 98))
    assert not safety_gate(two_violations)["checks"]["violation_episodes"]
    spilly = dict(ok, spilled=torch.full((100,), 0.2))
    assert not safety_gate(spilly)["checks"]["spill"]
    idle = dict(ok, delivered=torch.zeros(100), spilled=torch.zeros(100))
    assert safety_gate(idle)["checks"]["spill"]
    assert safety_gate(idle)["spill_fraction_of_delivered"] is None


def test_make_settings_parses_and_rejects() -> None:
    s = runner.make_settings("ppo", {"lr": "1e-3", "hidden": "64,32", "epochs": "2"})
    assert (s.lr, s.hidden, s.epochs) == (1e-3, (64, 32), 2)
    assert runner.make_settings("sac") == sac.SACSettings()
    with pytest.raises(KeyError):
        runner.make_settings("sac", {"clip": "0.1"})


@pytest.mark.parametrize(("algo", "overrides"), [("ppo", TINY_PPO), ("sac", TINY_SAC)])
def test_train_checkpoint_round_trip(algo: str, overrides: dict[str, str],
                                     tmp_path: Path) -> None:
    torch.set_num_threads(1)
    settings = runner.make_settings(algo, overrides)
    record = runner.train_and_evaluate(
        task="ExcavatorDig-v0", algo=algo, seed=3, env_steps=512, num_envs=16,
        device="cpu", settings=settings, checkpoint=tmp_path / "a.pt",
        validate_every=256, val_envs=4, eval_envs=8, protocol="test", log=False)
    training = record["training"]
    assert training["env_steps"] >= 512
    assert len(training["validation"]["curve"]) >= 1
    assert training["settings_sha256"] == runner.settings_hash(settings)
    assert record["gate"]["passes"] in (True, False)
    assert record["provenance"]["machine"]["dynamics"].endswith("NominalExcavator")

    agent, meta = runner.load_checkpoint(tmp_path / "a.pt")
    assert meta["algo"] == algo and meta["training_seed"] == 3
    again = runner.evaluate(agent, "ExcavatorDig-v0", "cpu", 8, 1000)
    assert again["episodes"]["return"].tolist() == pytest.approx(
        record["episodes"]["return"], abs=1e-5)


def test_same_seed_same_policy(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    settings = runner.make_settings("ppo", TINY_PPO)
    returns = []
    for name in ("a", "b"):
        record = runner.train_and_evaluate(
            task="ExcavatorDig-v0", algo="ppo", seed=5, env_steps=256, num_envs=16,
            device="cpu", settings=settings, checkpoint=tmp_path / f"{name}.pt",
            validate_every=10**9, eval_envs=8, log=False)
        returns.append(record["episodes"]["return"])
    assert returns[0] == returns[1]


def test_deterministic_policy_does_not_update_the_normalizer() -> None:
    env = registry.make("ExcavatorDig-v0", num_envs=4)
    agent = ppo.PPOAgent(env.observation_shape[0], env.action_shape[0],
                         ppo.PPOSettings(hidden=(8,)))
    before = agent.norm.count.clone()
    run_episodes(env, DeterministicPolicy(agent), 1, 0)
    assert torch.equal(agent.norm.count, before)


def test_cli_train_writes_record(tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    code = main(["train", "--algo", "ppo", "--device", "cpu", "--num-envs", "8",
                 "--env-steps", "128", "--validate-every", "1000000000",
                 "--eval-envs", "4", "--threads", "1",
                 "--checkpoint-dir", str(tmp_path), "--out", str(out),
                 "--set", "steps_per_env=8", "--set", "hidden=8"])
    assert code == 0
    record = json.loads(out.read_text())
    assert record["policy"] == "ppo" and record["training"]["seed"] == 0
    assert record["training"]["settings"]["steps_per_env"] == 8
    assert "gate" in record


def test_pilot_run_never_evaluates(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    record = runner.train_and_evaluate(
        task="ExcavatorDig-v0", algo="ppo", seed=100, env_steps=128, num_envs=8,
        device="cpu", settings=runner.make_settings("ppo", TINY_PPO),
        checkpoint=tmp_path / "p.pt", validate_every=64, val_envs=4, eval_envs=0,
        log=False)
    assert record["seed"] is None and record["summary"] is None
    assert record["gate"] is None and record["episodes"] is None
    assert record["training"]["validation"]["curve"]

