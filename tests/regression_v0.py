"""Regression fixture for ExcavatorDig-v0: capture with ``python tests/regression_v0.py``.

Two short rollouts on two environments: actions from a formula with 4 s
episodes (two auto-resets), and the scripted cycle with 20 s episodes (one
auto-reset, after digging and dumping, so soil and fill are exercised). The fixture
holds per-step rewards, the last observation and every finished episode. A
change that moves these beyond the test tolerance changes the task and needs
a new task id (``docs/DECISIONS.md``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

import iron2field
from iron2field.control import ScriptedDigger

FIXTURE = Path(__file__).parent / "data" / "regression_v0.json"
NUM_ENVS, SEED = 2, 11
ROLLOUTS = {"formula": (4.0, 170), "scripted": (20.0, 420)}  # episode seconds, steps


def formula_action(t: int) -> torch.Tensor:
    """Deterministic actions with no random number generator."""
    return torch.tensor([[0.8 * math.sin(0.07 * t * (j + 1) + e) for j in range(4)]
                         for e in range(NUM_ENVS)])


def capture() -> dict[str, Any]:
    """Run both rollouts and return the fixture contents."""
    out: dict[str, Any] = {"task_id": "ExcavatorDig-v0", "seed": SEED}
    for name, (episode_seconds, steps) in ROLLOUTS.items():
        env = iron2field.make("ExcavatorDig-v0", NUM_ENVS, episode_seconds=episode_seconds)
        obs, _ = env.reset(seed=SEED)
        ctl = ScriptedDigger(NUM_ENVS, env.cfg.machine, env.cfg.site)
        rewards, episodes = [], []
        for t in range(steps):
            action = formula_action(t) if name == "formula" else ctl.act(obs)
            obs, reward, _, _, info = env.step(action)
            rewards.append(reward.tolist())
            if "final_episode" in info:
                ctl.reset_idx(info["final_index"])
                episodes.append({k: v.tolist() for k, v in info["final_episode"].items()})
        out[name] = {"rewards": rewards, "last_obs": obs.tolist(), "episodes": episodes}
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(capture()) + "\n", encoding="utf-8")
    print(f"wrote {FIXTURE}")
