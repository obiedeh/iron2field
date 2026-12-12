"""Gate-filtered checkpoint selection, and SAC step counting under action hold."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from iron2field import registry
from iron2field.algos import runner, sac

TINY_PPO = {"steps_per_env": "8", "epochs": "1", "minibatches": "2", "hidden": "16,16"}


def run(tmp_path: Path, select: str, max_violation: float | None = None) -> dict[str, object]:
    torch.set_num_threads(1)
    settings = runner.make_settings("ppo", TINY_PPO)
    return runner.train_and_evaluate(
        task="ExcavatorDig-v1", algo="ppo", seed=3, env_steps=16 * 8 * 4, num_envs=16,
        device="cpu", settings=settings, checkpoint=tmp_path / f"{select}.pt",
        validate_every=16 * 8, val_envs=4, val_seed=2500, eval_envs=4, eval_seed=2600,
        protocol="test", log=False, select=select, select_max_violation=max_violation)


def test_gated_best_keeps_the_best_gate_passing_validation_point(tmp_path: Path) -> None:
    record = run(tmp_path, "gated_best")
    training = record["training"]
    curve = training["validation"]["curve"]
    assert all("val_gate_passes" in p and "val_truck_contacts" in p for p in curve)
    passing = [p for p in curve if p["val_gate_passes"]]
    selection = training["selection"]
    assert selection["rule"] == "gated_best"
    if passing:
        top = max(p["val_delivered"] for p in passing)
        first_top = next(p for p in passing if p["val_delivered"] == top)
        assert selection["gated_point_found"]
        assert selection["env_steps"] == first_top["env_steps"]
    else:
        assert selection["env_steps"] == training["env_steps"]
    _, meta = runner.load_checkpoint(tmp_path / "gated_best.pt")
    assert meta["env_steps"] == selection["env_steps"]


def test_final_selection_is_the_default_and_keeps_the_last_update(tmp_path: Path) -> None:
    record = run(tmp_path, "final")
    training = record["training"]
    assert training["selection"]["env_steps"] == training["env_steps"]


def test_unknown_selection_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run(tmp_path, "best")


def test_sac_counts_env_steps_not_decisions_under_hold() -> None:
    env = registry.make("ExcavatorDig-v1", num_envs=32)
    settings = sac.SACSettings(action_hold=5, random_steps=0, batch_size=64,
                               buffer_size=10_000, hidden=(16, 16), updates_per_step=1)
    seen: list[int] = []
    sac.train(env, settings, 32 * 5 * 3, seed=0, progress_every=1,
              on_update=lambda steps, agent, stats: seen.append(steps))
    assert seen == [32 * 5, 32 * 5 * 2, 32 * 5 * 3]  # three held decisions, not fifteen


def test_violation_margin_is_recorded_and_a_zero_margin_still_selects(tmp_path: Path) -> None:
    record = run(tmp_path, "gated_best", max_violation=0.0)
    selection = record["training"]["selection"]
    assert selection["max_violation"] == 0.0
    curve = record["training"]["validation"]["curve"]
    eligible = [p for p in curve if p["val_gate_passes"] and p["val_violation_episodes"] == 0.0]
    if eligible:
        top = max(p["val_delivered"] for p in eligible)
        assert selection["env_steps"] == next(
            p for p in eligible if p["val_delivered"] == top)["env_steps"]


def test_evaluate_on_another_task_version_writes_a_record(tmp_path: Path) -> None:
    import json

    from iron2field.cli import main

    torch.set_num_threads(1)
    settings = runner.make_settings("ppo", TINY_PPO)
    runner.train_and_evaluate(
        task="ExcavatorDig-v2", algo="ppo", seed=1, env_steps=16 * 8, num_envs=16,
        device="cpu", settings=settings, checkpoint=tmp_path / "g.pt",
        validate_every=16 * 8, val_envs=2, eval_envs=0, protocol="test", log=False)
    out = tmp_path / "unguarded.json"
    assert main(["evaluate", "--checkpoint", str(tmp_path / "g.pt"), "--task",
                 "ExcavatorDig-v1", "--num-envs", "4", "--seed", "5",
                 "--out", str(out)]) == 0
    record = json.loads(out.read_text())
    assert record["task_id"] == "ExcavatorDig-v1"
    assert record["checkpoint"]["trained_on"] == "ExcavatorDig-v2"
    assert len(record["episodes"]["delivered"]) == 4
