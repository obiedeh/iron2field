"""Record every control step of whole episodes, for replay and rendering.

Run records keep per-episode totals; a replay keeps the motion: the state
before each step (so frame 0 is the start pose and the reset at the end of
the episode is never recorded), what the guard did on that step, and what
the step produced. One episode per environment, environments in rows.

Saved with ``torch.save`` as a dict of CPU tensors plus a ``meta`` dict, so
a renderer only needs torch. Arrays are (steps, envs, ...).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from iron2field.envs.excavator_dig import ExcavatorDigEnv
from iron2field.policies import Policy
from iron2field.safety.clearance import link_clearance

FRAME_KEYS = ("q", "swing", "fill", "link_clearance")
STEP_KEYS = ("command", "guard_braked", "delivered", "spilled", "violation")


def record_episode(env: ExcavatorDigEnv, policy: Policy, seed: int) -> dict[str, Any]:
    """Run one episode in every environment and keep each step.

    Returns per-step tensors keyed by ``FRAME_KEYS`` (state before the step)
    and ``STEP_KEYS`` (the step's command after the guard, whether the guard
    braked, and what the step delivered, spilled and counted as a
    violation), the person of each environment, and the episode totals the
    environment reported, so a replay can be checked against a run record.
    """
    obs, _ = env.reset(seed=seed)
    policy.reset_idx(torch.arange(env.num_envs, device=env.device))
    frames: dict[str, list[torch.Tensor]] = {k: [] for k in FRAME_KEYS + STEP_KEYS}
    person = {"present": env.scenario.person_present.cpu().clone(),
              "xy": env.scenario.person_xy.cpu().clone()}
    final: dict[str, torch.Tensor] = {}
    for _ in range(env.max_steps):
        s = env.state
        frames["q"].append(s.q.cpu().clone())
        frames["swing"].append(s.swing.cpu().clone())
        frames["fill"].append(s.fill.cpu().clone())
        frames["link_clearance"].append(link_clearance(
            s.q, s.swing, env.scenario, env.cfg.machine, env.cfg.task).cpu())
        guard_before = env.episode["guard_steps"].clone()
        violation_before = env.episode["violation_steps"].clone()
        obs, _, _, _, info = env.step(policy.act(obs))
        events = info["events"]
        frames["command"].append(env.prev_command.cpu().clone())
        frames["delivered"].append(events.delivered.cpu().clone())
        frames["spilled"].append(events.spilled.cpu().clone())
        if "final_episode" in info:
            final = {k: v.cpu() for k, v in info["final_episode"].items()}
            frames["guard_braked"].append(final["guard_steps"] - guard_before.cpu() > 0)
            frames["violation"].append(final["violation_steps"] - violation_before.cpu() > 0)
        else:
            frames["guard_braked"].append((env.episode["guard_steps"] - guard_before > 0).cpu())
            frames["violation"].append(
                (env.episode["violation_steps"] - violation_before > 0).cpu())
    out: dict[str, Any] = {k: torch.stack(v) for k, v in frames.items()}
    out["person_present"], out["person_xy"] = person["present"], person["xy"]
    out["episode"] = final
    return out


def save_replay(path: Path, replay: dict[str, Any], meta: dict[str, Any]) -> Path:
    """Write a replay and its metadata (task, policy, seed, provenance)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**replay, "meta": meta}, path)
    return path
