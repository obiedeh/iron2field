"""Per-step replays agree with the run's own episode totals."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from iron2field import registry
from iron2field.cli import main
from iron2field.policies import build
from iron2field.replay import record_episode
from iron2field.rollout import run_episodes
from iron2field.tasks.dig import DigTaskParams


def test_replay_totals_match_a_rollout() -> None:
    torch.set_num_threads(2)
    task = DigTaskParams(person_probability=1.0)
    env_a = registry.make("ExcavatorDig-v3", num_envs=16, task=task)
    env_b = registry.make("ExcavatorDig-v3", num_envs=16, task=task)
    replay = record_episode(env_a, build("scripted", env_a), seed=4)
    totals = run_episodes(env_b, build("scripted", env_b), 1, seed=4)["episodes"]
    steps = env_a.max_steps
    assert replay["q"].shape == (steps, 16, 3)
    assert torch.allclose(replay["delivered"].sum(0), totals["delivered"], atol=1e-4)
    assert torch.equal(replay["guard_braked"].sum(0).float(), totals["guard_steps"])
    assert torch.equal(replay["violation"].sum(0).float(), totals["violation_steps"])
    assert torch.equal(replay["episode"]["delivered"], totals["delivered"])
    # Frame 0 is the start pose, before any command.
    env_a.reset(seed=4)
    assert torch.equal(replay["q"][0], env_a.state.q.cpu())


def test_cli_refuses_the_evaluation_seed(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["replay", "--task", "ExcavatorDig-v3", "--seed", "1000",
              "--out", str(tmp_path / "r.pt")])
    assert main(["replay", "--task", "ExcavatorDig-v3", "--num-envs", "2", "--seed", "7",
                 "--out", str(tmp_path / "r.pt")]) == 0
    data = torch.load(tmp_path / "r.pt", weights_only=False)
    assert data["meta"]["seed"] == 7 and data["link_clearance"].shape[-1] == 3


def test_scene_poses_match_the_task_geometry(tmp_path: Path) -> None:
    import json
    import math

    assert main(["replay", "--task", "ExcavatorDig-v3", "--num-envs", "2", "--seed", "7",
                 "--out", str(tmp_path / "r.pt")]) == 0
    assert main(["scene", "--replay", str(tmp_path / "r.pt"), "--env", "1",
                 "--out", str(tmp_path / "s.json")]) == 0
    scene = json.loads((tmp_path / "s.json").read_text())
    data = torch.load(tmp_path / "r.pt", weights_only=False)
    steps = len(scene["swing"])
    assert steps == data["q"].shape[0] and len(scene["joints"][0]) == 4
    g = scene["geometry"]
    for t in (0, steps // 2, steps - 1):
        joints = scene["joints"][t]
        boom, stick, bucket, tip = (torch.tensor(p, dtype=torch.float64) for p in joints)
        # Boom pivot fixed on the house; link lengths preserved.
        assert math.isclose(float(torch.linalg.vector_norm(boom[:2])), g["pivot_radius"],
                            abs_tol=1e-6)
        assert math.isclose(float(boom[2]), g["pivot_height"], abs_tol=1e-6)
        for a, b, length in ((boom, stick, g["boom_length"]), (stick, bucket, g["stick_length"]),
                             (bucket, tip, g["bucket_length"])):
            assert math.isclose(float(torch.linalg.vector_norm(b - a)), length, abs_tol=1e-6)
        # Every joint lies in the vertical plane at the swing angle.
        swing = scene["swing"][t]
        assert math.isclose(math.atan2(float(tip[1]), float(tip[0])) % (2 * math.pi),
                            swing % (2 * math.pi), abs_tol=1e-6)
    if scene["person"]["present"]:
        expected = data["link_clearance"][:, 1].amin(-1)
        assert torch.allclose(torch.tensor(scene["clearance"], dtype=torch.float64),
                              expected.double(), atol=1e-6)
