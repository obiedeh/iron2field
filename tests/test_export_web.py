"""The 3D page's export must agree with the run it came from."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from iron2field import policies, registry
from iron2field.replay import record_episode

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("export_web", ROOT / "tools/render/export_web.py")
assert spec and spec.loader
export_web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_web)


@pytest.fixture(scope="module")
def replay():
    """One short batch of recorded episodes with the metadata the command writes."""
    env = registry.make("ExcavatorDig-v3", num_envs=2, device="cpu")
    out = record_episode(env, policies.build("scripted", env, seed=2600), 2600)
    out["meta"] = {"task_id": "ExcavatorDig-v3", "policy": "scripted", "seed": 2600,
                   "dt": env.cfg.dt, "config": dataclasses.asdict(env.cfg),
                   "provenance": {"git_commit": "test"}}
    return out


def test_export_matches_run(replay):
    """Steps, totals and provenance survive the export."""
    episode = export_web.export_episode(replay, 1)
    assert len(episode["joints"]) == len(episode["swing"]) == replay["q"].shape[0]
    assert episode["totals"]["delivered"] == pytest.approx(
        float(replay["episode"]["delivered"][1]), abs=1e-3)
    assert episode["lane"] == "simulation"
    assert episode["provenance"] == {"git_commit": "test"}


def test_export_refuses_wrong_totals(replay):
    """A replay whose steps do not add up to its totals is not exported."""
    broken = {**replay, "delivered": replay["delivered"] + torch.tensor(0.01)}
    with pytest.raises(ValueError, match="per-step delivery"):
        export_web.export_episode(broken, 0)


def test_page_lists_existing_episodes():
    """Every episode in the menu has its file, and each names its source."""
    page = ROOT / "site" / "replay3d"
    for entry in json.loads((page / "episodes.json").read_text()):
        episode = json.loads((page / "episodes" / f"{entry['name']}.json").read_text())
        assert len(episode["source_sha256"]) == 64
        assert episode["provenance"]["git_commit"]
