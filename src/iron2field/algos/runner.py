"""Train a learner, checkpoint it, evaluate it, and write its run record.

One run of the comparison protocol, end to end:

1. build ``num_envs`` training environments and train for ``env_steps``,
   logging the deterministic policy on the validation scenarios
   (``val_seed``) every ``validate_every`` steps; the curve decides nothing;
2. save the final agent as a checkpoint;
3. evaluate the final agent with its mean action on the evaluation scenarios
   (``eval_seed``, one episode in each of ``eval_envs`` environments), the
   same pairing the reference records use; ``eval_envs=0`` skips it, for a
   pilot that must not see the evaluation scenarios;
4. return a run record with the evaluation, the safety gate, the training
   settings and their hash, the checkpoint's SHA-256 and the curve.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from pathlib import Path
from typing import Any, get_origin, get_type_hints

import torch
from torch import nn

from iron2field import registry
from iron2field.algos import ppo, sac
from iron2field.algos.common import DeterministicPolicy
from iron2field.algos.curriculum import StartCurriculum, StartStateBank
from iron2field.evaluation import safety_gate
from iron2field.records import provenance, summarize
from iron2field.rollout import run_episodes

CHECKPOINT_FORMAT = "iron2field.checkpoint/1"
SETTINGS: dict[str, type[Any]] = {"ppo": ppo.PPOSettings, "sac": sac.SACSettings}


def make_settings(algo: str, overrides: dict[str, str] | None = None) -> Any:
    """Protocol settings for ``algo`` with ``key=value`` overrides applied."""
    cls = SETTINGS[algo]
    if not overrides:
        return cls()
    hints = get_type_hints(cls)
    values: dict[str, Any] = {}
    for key, raw in overrides.items():
        if key not in hints:
            raise KeyError(f"{algo} has no setting {key!r}; settings: {sorted(hints)}")
        kind = hints[key]
        if kind is bool:
            if raw.lower() not in ("true", "false", "1", "0"):
                raise ValueError(f"{key} expects true or false, got {raw!r}")
            values[key] = raw.lower() in ("true", "1")
        elif get_origin(kind) is tuple:
            values[key] = tuple(int(x) for x in raw.split(",") if x)
        else:
            values[key] = kind(raw)
    return dataclasses.replace(cls(), **values)


def settings_hash(settings: Any) -> str:
    """SHA-256 of a settings dataclass serialized with sorted keys."""
    payload = json.dumps(dataclasses.asdict(settings), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def build_agent(algo: str, obs_dim: int, act_dim: int, settings: Any) -> nn.Module:
    """Build an untrained agent of ``algo`` with the given settings."""
    if algo == "ppo":
        return ppo.PPOAgent(obs_dim, act_dim, settings)
    if algo == "sac":
        return sac.SACAgent(obs_dim, act_dim, settings)
    raise KeyError(f"unknown algorithm {algo!r}; choose ppo or sac")


def save_checkpoint(path: Path, agent: nn.Module, meta: dict[str, Any]) -> str:
    """Write the agent and its metadata; return the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": CHECKPOINT_FORMAT, **meta,
                "state_dict": {k: v.cpu() for k, v in agent.state_dict().items()}}, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_checkpoint(path: Path, device: str | torch.device = "cpu"
                    ) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild a saved agent on ``device``; returns ``(agent, metadata)``."""
    data = torch.load(path, map_location=device, weights_only=True)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not an {CHECKPOINT_FORMAT} checkpoint")
    raw = dict(data["settings"])
    raw["hidden"] = tuple(raw["hidden"])
    settings = SETTINGS[data["algo"]](**raw)
    agent = build_agent(data["algo"], data["obs_dim"], data["act_dim"], settings)
    agent.load_state_dict(data["state_dict"])
    agent.to(device).eval()
    meta = {k: v for k, v in data.items() if k != "state_dict"}
    return agent, meta


SELECTIONS = ("final", "gated_best")


def evaluate(agent: nn.Module, task: str, device: str | torch.device, num_envs: int,
             seed: int, env: Any = None) -> dict[str, Any]:
    """One episode per environment with the mean action; ``run_episodes`` output.

    ``env`` replaces the registered environment (for example a perturbed plant).
    """
    if env is None:
        env = registry.make(task, num_envs=num_envs, device=device)
    policy = DeterministicPolicy(agent)  # type: ignore[arg-type]
    return run_episodes(env, policy, 1, seed)


def train_and_evaluate(*, task: str, algo: str, seed: int, env_steps: int, num_envs: int,
                       device: str, settings: Any, checkpoint: Path,
                       validate_every: int, val_envs: int = 200, val_seed: int = 2000,
                       eval_envs: int = 1000, eval_seed: int = 1000,
                       protocol: str | None = None, log: bool = True,
                       start_bank_probability: float = 0.0, start_bank_seed: int = 3000,
                       start_bank_envs: int = 64,
                       start_bank_stratify: bool = False,
                       select: str = "final",
                       select_max_violation: float | None = None) -> dict[str, Any]:
    """Run one protocol run end to end and return its run record.

    ``start_bank_probability > 0`` installs the start-state curriculum on the
    training environments only (``iron2field.algos.curriculum``).

    ``select`` picks the checkpoint that is saved and evaluated: ``final`` is
    the last update; ``gated_best`` is the validation point with the most
    delivery among those whose validation episodes pass the full safety gate,
    falling back to the final update when none passes. With
    ``select_max_violation`` a point also needs at most that fraction of
    validation episodes with a violation, a margin under the gate's limit
    so that a kept checkpoint is unlikely to cross it on the evaluation
    seed. Selection reads the validation seed only, never the evaluation
    seed.
    """
    if select not in SELECTIONS:
        raise ValueError(f"select must be one of {SELECTIONS}, not {select!r}")
    env = registry.make(task, num_envs=num_envs, device=device)
    curriculum = None
    if start_bank_probability > 0:
        bank = StartStateBank.from_scripted(task, start_bank_envs, start_bank_seed, device)
        curriculum = StartCurriculum(bank, start_bank_probability, seed,
                                     stratify=start_bank_stratify)
        curriculum.install(env)
    prov = provenance(env.cfg, env.device, env.dynamics, env.params)
    curve: list[dict[str, Any]] = []
    next_check = [validate_every]
    best: dict[str, Any] = {"delivered": -1.0, "env_steps": None, "state": None}
    steps_done = [0]
    start = time.perf_counter()

    def validate(steps: int, agent: nn.Module, stats: dict[str, float]) -> None:
        """Log the validation curve at the configured interval."""
        steps_done[0] = steps
        if steps < next_check[0]:
            return
        while next_check[0] <= steps:
            next_check[0] += validate_every
        out = evaluate(agent, task, device, val_envs, val_seed)
        eps = out["episodes"]
        gate = safety_gate(eps)
        point = {
            "env_steps": steps,
            "wall_seconds": round(time.perf_counter() - start, 1),
            "val_delivered": round(eps["delivered"].mean().item(), 6),
            "val_violation_episodes": round(
                (eps["violation_steps"] > 0).float().mean().item(), 6),
            "val_return": round(eps["return"].mean().item(), 6),
            "val_truck_contacts": round(gate["truck_contacts_per_episode"], 6),
            "val_gate_passes": gate["passes"],
            **{k: round(v, 6) for k, v in stats.items()},
        }
        curve.append(point)
        eligible = gate["passes"] and (
            select_max_violation is None
            or gate["violation_episode_fraction"] <= select_max_violation)
        if eligible and point["val_delivered"] > best["delivered"]:
            best.update(delivered=point["val_delivered"], env_steps=steps,
                        state={k: v.detach().clone() for k, v in agent.state_dict().items()})
        if log:
            print(json.dumps(point), flush=True)

    if algo == "ppo":
        agent: nn.Module = ppo.train(env, settings, env_steps, seed, validate)
    elif algo == "sac":
        agent = sac.train(env, settings, env_steps, seed, validate)
    else:
        raise KeyError(f"unknown algorithm {algo!r}; choose ppo or sac")
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    train_wall = time.perf_counter() - start
    selected_steps = steps_done[0]
    if select == "gated_best" and best["state"] is not None:
        agent.load_state_dict(best["state"])
        selected_steps = best["env_steps"]

    meta = {"algo": algo, "task_id": task, "training_seed": seed,
            "env_steps": selected_steps, "obs_dim": env.observation_shape[0],
            "act_dim": env.action_shape[0], "settings": dataclasses.asdict(settings)}
    agent.eval()
    sha = save_checkpoint(checkpoint, agent, meta)
    evaluation: dict[str, Any] = {
        "seed": None, "num_envs": 0, "episodes_per_env": 0, "summary": None,
        "gate": None, "episodes": None, "env_steps": 0, "wall_seconds": 0.0}
    if eval_envs > 0:
        out = evaluate(agent, task, device, eval_envs, eval_seed)
        episodes = out["episodes"]
        evaluation = {
            "seed": eval_seed,
            "num_envs": eval_envs,
            "episodes_per_env": 1,
            "summary": {k: summarize(v) for k, v in episodes.items()},
            "gate": safety_gate(episodes),
            "episodes": {k: [round(x, 6) for x in v.tolist()] for k, v in episodes.items()},
            "env_steps": out["env_steps"],
            "wall_seconds": round(out["wall_seconds"], 3),
        }
    return {
        "task_id": task,
        "lane": "simulation",
        "policy": algo,
        **evaluation,
        "training": {
            "protocol": protocol,
            "algo": algo,
            "seed": seed,
            "env_steps": steps_done[0],
            "num_envs": num_envs,
            "wall_seconds": round(train_wall, 1),
            "settings": dataclasses.asdict(settings),
            "settings_sha256": settings_hash(settings),
            "curriculum": None if curriculum is None else curriculum.describe(),
            "checkpoint": checkpoint.name,
            "selection": {"rule": select, "max_violation": select_max_violation,
                          "env_steps": selected_steps,
                          "gated_point_found": best["state"] is not None},
            "checkpoint_sha256": sha,
            "validation": {"seed": val_seed, "num_envs": val_envs, "curve": curve},
        },
        "config": dataclasses.asdict(env.cfg),
        "provenance": prov,
    }
