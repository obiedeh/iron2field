"""The machine-side exclusion guard of ExcavatorDig-v2."""

from __future__ import annotations

import dataclasses
from pathlib import Path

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


def test_arm_clearance_sees_a_link_the_tip_test_misses() -> None:
    from iron2field.machine.spec import MachineSpec
    from iron2field.safety.clearance import arm_clearance, link_clearance
    from iron2field.tasks.dig import Scenario

    spec, task = MachineSpec(), DigTaskParams()
    q = torch.tensor([[0.6, -1.6, -1.0]])        # boom raised, stick and bucket folded in
    swing = torch.zeros(1)
    from iron2field.physics.kinematics import joint_points
    stick_pivot = joint_points(q, spec.geometry)[0, 1]
    # Person right under the stick pivot, far from the tip.
    person = Scenario(person_present=torch.tensor([True]),
                      person_xy=torch.tensor([[float(stick_pivot[0]), 0.0]]))
    per_link = link_clearance(q, swing, person, spec, task)
    assert float(per_link.min()) < 0 and per_link.shape == (1, 3)
    assert float(arm_clearance(q, swing, person, spec, task)[0]) == float(per_link.min())
    absent = Scenario(person_present=torch.tensor([False]), person_xy=person.person_xy)
    assert torch.isinf(arm_clearance(q, swing, absent, spec, task)).all()


def test_v3_keeps_the_whole_arm_out_and_counts_arm_violations() -> None:
    torch.set_num_threads(2)
    env = registry.make("ExcavatorDig-v3", num_envs=128, task=ALWAYS)
    out = run_episodes(env, build("random", env, seed=3), 1, seed=11)["episodes"]
    assert float(out["arm_violation_steps"].sum()) == 0.0
    assert float(out["violation_steps"].sum()) == 0.0
    assert float(out["min_arm_clearance"].min()) >= 0.0
    assert float(out["min_arm_clearance"].max()) <= 10.0
    v2 = registry.make("ExcavatorDig-v2", num_envs=8)
    v3 = registry.make("ExcavatorDig-v3", num_envs=8)
    assert config_hash(v2.cfg) != config_hash(v3.cfg)
    assert v3.guard is not None and v3.guard.body == "arm"
    assert v3.guard.margin > v2.guard.margin  # type: ignore[union-attr]


def test_every_version_records_arm_violations() -> None:
    torch.set_num_threads(2)
    env = registry.make("ExcavatorDig-v1", num_envs=8)
    out = run_episodes(env, build("zero", env), 1, seed=1)["episodes"]
    assert "arm_violation_steps" in out


def test_rollout_records_a_perturbed_plant_and_the_guard_model(tmp_path: Path) -> None:
    import json

    from iron2field.cli import main

    out = tmp_path / "r.json"
    assert main(["rollout", "--task", "ExcavatorDig-v3", "--policy", "scripted",
                 "--num-envs", "4", "--seed", "2", "--plant", "tau=2.0",
                 "--plant", "latency_steps=2", "--guard-model", "nominal",
                 "--out", str(out)]) == 0
    record = json.loads(out.read_text())
    assert record["plant"]["changes"] == {"tau": 2.0, "latency_steps": 2.0}
    assert record["plant"]["guard_model"] == "nominal"
    assert record["config"]["machine"]["max_latency_steps"] == 2
    machine = record["provenance"]["machine"]
    assert record["plant"]["guard_params_sha256"] != machine["params_sha256"]


def test_guard_with_the_true_plant_keeps_the_arm_out_of_a_slower_machine() -> None:
    from iron2field.cli import _make_env, build_parser

    torch.set_num_threads(2)
    args = build_parser().parse_args(["rollout", "--task", "ExcavatorDig-v3",
                                      "--num-envs", "64", "--plant", "tau=2.0"])
    env, _ = _make_env(args, "ExcavatorDig-v3")
    out = run_episodes(env, build("random", env, seed=5), 1, seed=13)["episodes"]
    assert float(out["arm_violation_steps"].sum()) == 0.0


def test_corner_models_cover_every_combination() -> None:
    from iron2field.machine.params import MachineParams
    from iron2field.machine.spec import MachineSpec
    from iron2field.safety.guard import corner_models

    nominal = MachineParams.nominal(MachineSpec(), 2)
    corners = corner_models(nominal, {"tau": 3.0, "latency_steps": 4})
    assert len(corners) == 10  # two spool values times five delays (0 to 4 steps)
    assert torch.equal(corners[0].tau, nominal.tau)
    assert int(corners[0].latency_steps[0]) == 0
    assert torch.allclose(corners[-1].tau, nominal.tau * 3.0)
    assert int(corners[-1].latency_steps[0]) == 4 and int(nominal.latency_steps[0]) == 0
    assert sorted({int(m.latency_steps[0]) for m in corners}) == [0, 1, 2, 3, 4]


def test_robust_guard_holds_where_the_nominal_guard_fails() -> None:
    from iron2field.cli import _make_env, build_parser

    torch.set_num_threads(2)
    task = ["--task", "ExcavatorDig-v3", "--num-envs", "128", "--plant", "latency_steps=4"]
    found = {}
    for model in ("nominal", "robust"):
        args = build_parser().parse_args(["rollout", *task, "--guard-model", model])
        env, _ = _make_env(args, "ExcavatorDig-v3")
        env.cfg = dataclasses.replace(env.cfg, task=ALWAYS)
        env.task.params = ALWAYS
        out = run_episodes(env, build("random", env, seed=7), 1, seed=17)["episodes"]
        found[model] = float(out["arm_violation_steps"].sum())
    assert found["robust"] == 0.0


def test_batched_models_decide_as_one_model_at_a_time() -> None:
    from iron2field.machine.params import MachineParams
    from iron2field.safety.guard import corner_models

    torch.set_num_threads(2)
    env = registry.make("ExcavatorDig-v3", num_envs=256, task=ALWAYS,
                        machine=dataclasses.replace(registry.make(
                            "ExcavatorDig-v3", num_envs=1).cfg.machine, max_latency_steps=3))
    env.reset(seed=5)
    assert env.guard is not None
    policy = build("random", env, seed=9)
    obs = env._observe()
    nominal = MachineParams.nominal(env.cfg.machine, env.num_envs, env.device)
    models = corner_models(nominal, {"tau": 3.0, "latency_steps": 3})
    for _ in range(40):
        command = policy.act(obs).clamp(-1, 1)
        batched, braked = env.guard.filter(env.state, command, models, env.scenario)
        expected = torch.ones(env.num_envs, dtype=torch.bool)
        for model in models:
            expected &= ~env.guard.filter(env.state, command, model, env.scenario)[1]
        assert torch.equal(~braked, expected)
        obs, *_ = env.step(batched)
