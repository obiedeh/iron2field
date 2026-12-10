"""Roll a policy out for whole episodes and collect per-episode results."""

from __future__ import annotations

import time
from typing import Any

import torch

from iron2field.envs.excavator_dig import EPISODE_KEYS, ExcavatorDigEnv
from iron2field.policies import Policy


def run_episodes(env: ExcavatorDigEnv, policy: Policy, episodes_per_env: int,
                 seed: int) -> dict[str, Any]:
    """Run ``episodes_per_env`` full episodes in every environment.

    Returns per-episode tensors keyed as in ``EPISODE_KEYS``, plus the number
    of environment steps and the wall time.
    """
    obs, _ = env.reset(seed=seed)
    policy.reset_idx(torch.arange(env.num_envs, device=env.device))
    results: dict[str, list[torch.Tensor]] = {k: [] for k in EPISODE_KEYS}
    steps = 0
    start = time.perf_counter()
    for _ in range(episodes_per_env * env.max_steps):
        obs, _, _, _, info = env.step(policy.act(obs))
        steps += env.num_envs
        if "final_episode" in info:
            for key in EPISODE_KEYS:
                results[key].append(info["final_episode"][key].cpu())
            policy.reset_idx(info["final_index"])
    wall = time.perf_counter() - start
    return {
        "episodes": {k: torch.cat(v) for k, v in results.items()},
        "env_steps": steps,
        "wall_seconds": wall,
    }
