"""Contracts a learner relies on: random streams, final observation, records, regression."""

from __future__ import annotations

import json
import math

import torch
from regression_v0 import FIXTURE, capture

import iron2field
from iron2field.envs.excavator_dig import plant_seed
from iron2field.machine.dynamics import NominalExcavator
from iron2field.machine.params import MachineParams
from iron2field.machine.state import MachineState
from iron2field.records import machine_provenance, params_hash, provenance
from iron2field.tasks import ACT_DIM


class NoisyExcavator(NominalExcavator):
    """Nominal model plus spool noise drawn from the plant generator."""

    def step(self, state: MachineState, command: torch.Tensor, params: MachineParams,
             dt: float, generator: torch.Generator | None = None,
             ) -> tuple[MachineState, object]:
        """Perturb the command with the plant generator, then step the nominal model."""
        noise = torch.randn(command.shape, generator=generator, device=command.device)
        return super().step(state, command + 0.2 * noise, params, dt, generator)


def _noisy_env(n: int = 3) -> iron2field.ExcavatorDigEnv:
    """Environment on the noisy plant."""
    env = iron2field.make("ExcavatorDig-v0", n, episode_seconds=1.0)
    env.dynamics = NoisyExcavator(env.cfg.machine, env.cfg.site, env.device)
    return env


def _roll(env: iron2field.ExcavatorDigEnv, seed: int | None, steps: int = 30):
    """Reset with ``seed`` and step zero actions; return the last observation."""
    obs, _ = env.reset(seed=seed)
    for _ in range(steps):
        obs, *_ = env.step(torch.zeros(env.num_envs, ACT_DIM))
    return obs


def test_plant_noise_is_seeded():
    """Same seed, same noisy rollout; different seed, different rollout."""
    a = _roll(_noisy_env(), seed=4)
    b = _roll(_noisy_env(), seed=4)
    c = _roll(_noisy_env(), seed=5)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_plant_noise_does_not_shift_scenarios():
    """Scenario draws are the same with and without plant noise."""
    quiet = iron2field.make("ExcavatorDig-v0", 3, episode_seconds=1.0)
    noisy = _noisy_env()
    for env in (quiet, noisy):
        env.reset(seed=9)
        for _ in range(env.max_steps):
            env.step(torch.zeros(3, ACT_DIM))
    assert torch.equal(quiet.scenario.person_xy, noisy.scenario.person_xy)
    assert torch.equal(quiet.scenario.person_present, noisy.scenario.person_present)


def test_unseeded_reset_continues_the_streams():
    """reset(seed=None) does not reseed either generator."""
    env = _noisy_env()
    env.reset(seed=2)
    plant = env.plant_generator.get_state()
    scen = env.generator.get_state()
    env.reset()
    assert torch.equal(env.plant_generator.get_state(), plant)
    assert not torch.equal(env.generator.get_state(), scen)  # consumed by the draw
    assert plant_seed(2) != plant_seed(3)
    assert 0 <= plant_seed(2) < 2**63


def test_final_obs_is_the_observation_before_reset():
    """final_obs rows match final_index and carry the end-of-episode state."""
    env = iron2field.make("ExcavatorDig-v0", 2, episode_seconds=1.0)
    env.reset(seed=0)
    zero = torch.zeros(2, ACT_DIM)
    for _ in range(env.max_steps - 1):
        _, _, _, _, info = env.step(zero)
        assert "final_obs" not in info
    obs, _, _, trunc, info = env.step(zero)
    assert trunc.all()
    final = info["final_obs"]
    assert final.shape == (2, obs.shape[1])
    assert torch.equal(info["final_index"], torch.arange(2))
    assert not torch.equal(final, obs)  # obs is already the new episode


def test_record_names_the_plant():
    """Provenance names the dynamics class and hashes every machine's parameters."""
    env = iron2field.make("ExcavatorDig-v0", 4)
    prov = provenance(env.cfg, env.device, env.dynamics, env.params)
    machine = prov["machine"]
    assert machine["dynamics"] == "iron2field.machine.dynamics.NominalExcavator"
    assert machine["params"]["soil_density"] == env.params.soil_density[0].item()
    changed = MachineParams.nominal(env.cfg.machine, 4)
    changed.soil_density[2] += 100.0
    other = machine_provenance(env.dynamics, changed)
    assert other["params_sha256"] != machine["params_sha256"]
    assert set(other["params"]["soil_density"]) == {"min", "mean", "max"}
    assert params_hash(env.params) == machine["params_sha256"]


def test_rollouts_match_the_regression_fixture():
    """ExcavatorDig-v0 still produces the committed rollouts, within float tolerance."""
    torch.set_num_threads(1)
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))
    cur = capture()
    for name in ("formula", "scripted"):
        for field in ("rewards", "last_obs"):
            got = torch.tensor(cur[name][field])
            want = torch.tensor(ref[name][field])
            assert torch.allclose(got, want, rtol=1e-4, atol=1e-5), (name, field)
        assert len(cur[name]["episodes"]) == len(ref[name]["episodes"])
        for got_ep, want_ep in zip(cur[name]["episodes"], ref[name]["episodes"], strict=True):
            for key, want_v in want_ep.items():
                for g, w in zip(got_ep[key], want_v, strict=True):
                    assert math.isclose(g, w, rel_tol=1e-4, abs_tol=1e-5), (name, key)
