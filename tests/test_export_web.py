"""The 3D page's export must meet the replay standard and agree with its run."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from iron2field import policies, registry
from iron2field.replay import record_episode, replay_meta
from iron2field.rollout import run_episodes
from iron2field.tasks.dig import DigTaskParams

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "render"
sys.path.insert(0, str(TOOLS))
SHORT: dict[str, Any] = {"episode_seconds": 20.0, "task": DigTaskParams(person_probability=1.0)}


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


export_web, check_replay = _load("export_web"), _load("check_replay")


def _env() -> Any:
    return registry.make("ExcavatorDig-v3", num_envs=4, device="cpu", **SHORT)


@pytest.fixture(scope="module")
def replay():
    """Short recorded episodes with the metadata the command writes."""
    torch.set_num_threads(2)
    env = _env()
    meta = replay_meta(env, "ExcavatorDig-v3", "scripted", 2600)
    # A CI checkout may lack git history or a board label; the values are not under test.
    meta["provenance"].update(git_commit="0" * 40, git_dirty=False)
    return {**record_episode(env, policies.build("scripted", env, seed=2600), 2600), "meta": meta}


def test_export_passes_the_standard_and_matches_a_separate_run(replay, tmp_path):
    """The checker accepts the file, and a second rollout reports the same totals."""
    env = _env()
    totals = run_episodes(env, policies.build("scripted", env, seed=2600), 1, seed=2600)
    for index in range(4):
        episode = {**export_web.export_episode(replay, index), "source_sha256": "0" * 64}
        report = {k: float(v[index]) for k, v in totals["episodes"].items()}
        file, quoted = tmp_path / "episode.json", tmp_path / "report.json"
        file.write_text(json.dumps(episode))
        quoted.write_text(json.dumps(report))
        assert check_replay.main([str(file), "--report", str(quoted), "--showcase"]) == 0


def test_poses_and_events_come_from_the_steps(replay):
    """Links have the machine's lengths, and events cover exactly the active steps."""
    episode = export_web.export_episode(replay, 1)
    geometry = episode["scene"]["machine"]["geometry"]
    bodies = episode["bodies"]
    for inner, outer in (("boom", "stick"), ("stick", "bucket")):
        for i in range(0, episode["steps"], 40):
            end = export_web.far_end(bodies[inner]["position"][i], bodies[inner]["orientation"][i],
                                     geometry[f"{inner}_length"])
            assert end == pytest.approx(bodies[outer]["position"][i], abs=1e-3)
    dt = episode["conventions"]["dt"]
    braking = sum(e["end"] - e["start"] for e in episode["events"] if e["type"] == "guard_brake")
    assert braking == pytest.approx(episode["outcome"]["guard_steps"] * dt, abs=1e-6)
    assert episode["outcome"]["guard_steps"] > 0


def test_runs_of_keeps_both_edges():
    """Runs that touch the first or last step are closed."""
    assert export_web.runs_of([True, False, True, True]) == [(0, 1), (2, 4)]
    assert export_web.runs_of([]) == []


def test_export_refuses_a_bad_recording(replay):
    """Wrong totals, a joint past its limit or missing provenance stop the export."""
    with pytest.raises(ValueError, match="per-step delivered"):
        export_web.export_episode({**replay, "delivered": replay["delivered"] + 0.01}, 0)
    with pytest.raises(ValueError, match="leaves its limits"):
        export_web.export_episode({**replay, "q": replay["q"] + 3.0}, 0)
    old = {k: v for k, v in replay["meta"].items() if k != "run_id"}
    with pytest.raises(ValueError, match="record the run again"):
        export_web.export_episode({**replay, "meta": old}, 0)
    nameless = copy.deepcopy(replay["meta"])
    del nameless["provenance"]["simulator_version"]
    with pytest.raises(ValueError, match="simulator_version"):
        export_web.export_episode({**replay, "meta": nameless}, 0)


def test_the_written_rule_picks_the_episodes():
    """Typical is nearest the median, worst is the lowest, ties go to the first."""
    recorded = {"episode": {"delivered": torch.tensor([3.0, 0.0, 2.0, 2.0, 0.0])}}
    assert export_web.pick_episode(recorded, "typical") == 2
    assert export_web.pick_episode(recorded, "worst") == 1


def test_page_episodes_meet_the_standard():
    """Every episode in the menu passes the checker, and each controller shows all three roles."""
    page = ROOT / "site" / "replay3d"
    roles: dict[str, set[str]] = {}
    names = [entry["name"] for entry in json.loads((page / "episodes.json").read_text())]
    assert {f"{n}.json" for n in names} == {f.name for f in (page / "episodes").iterdir()}
    for name in names:
        file = page / "episodes" / f"{name}.json"
        assert check_replay.main([str(file), "--showcase"]) == 0
        episode = json.loads(file.read_text())
        assert episode["provenance"]["git_dirty"] is False
        roles.setdefault(episode["policy"], set()).add(episode["selection"]["role"])
    assert all(r == {"typical", "worst", "shown"} for r in roles.values())
