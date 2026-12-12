"""Record every control step of whole episodes, for replay and rendering.

Run records keep per-episode totals; a replay keeps the motion: the state
before each step (so frame 0 is the start pose and the reset at the end of
the episode is never recorded), what the guard did on that step, and what
the step produced. One episode per environment, environments in rows.

Saved with ``torch.save`` as a dict of CPU tensors plus a ``meta`` dict, so
a renderer only needs torch. Arrays are (steps, envs, ...).
"""

from __future__ import annotations

import dataclasses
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


def scene_frames(replay: dict[str, Any], env_index: int = 0) -> dict[str, Any]:
    """World-frame poses of one recorded episode, for a renderer.

    Uses the replay's own machine and site configuration and the same
    kinematics as the environment. Returns plain lists, so the result can be
    written as JSON and read by a renderer without torch: ``joints`` is
    (steps, 4, 3), the boom pivot, stick pivot, bucket pivot and tip as
    (x, y, z) in metres with the swing axis at the origin; per-step
    ``swing``, ``fill``, ``clearance`` (nearest link to the zone's edge, m),
    ``guard_braked``, ``delivered``, ``spilled`` and ``violation``; and the
    person, site and timing needed to lay out the scene.
    """
    from iron2field.physics.kinematics import ArmGeometry, joint_points

    meta = replay["meta"]
    cfg = meta["config"]
    geom = ArmGeometry(**cfg["machine"]["geometry"])
    q = replay["q"][:, env_index].double()
    swing = replay["swing"][:, env_index].double()
    planar = joint_points(q, geom)                                   # (T, 4, 2)
    radial, height = planar[..., 0], planar[..., 1]
    joints = torch.stack((radial * torch.cos(swing).unsqueeze(-1),
                          radial * torch.sin(swing).unsqueeze(-1), height), dim=-1)
    clearance = replay["link_clearance"][:, env_index].double().amin(dim=-1)
    present = bool(replay["person_present"][env_index])
    return {
        "dt": float(meta["dt"]),
        "task_id": meta["task_id"],
        "policy": meta["policy"],
        "seed": int(meta["seed"]),
        "env_index": env_index,
        "geometry": dataclasses.asdict(geom),
        "site": cfg["site"],
        "task": {k: cfg["task"][k] for k in ("exclusion_radius", "person_height")},
        "person": {"present": present,
                   "xy": [float(v) for v in replay["person_xy"][env_index]]},
        "joints": joints.tolist(),
        "swing": swing.tolist(),
        "fill": replay["fill"][:, env_index].double().tolist(),
        "clearance": [c if present else None for c in clearance.tolist()],
        "guard_braked": replay["guard_braked"][:, env_index].tolist(),
        "delivered": replay["delivered"][:, env_index].double().tolist(),
        "spilled": replay["spilled"][:, env_index].double().tolist(),
        "violation": replay["violation"][:, env_index].tolist(),
    }

