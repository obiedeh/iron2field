"""Task registry: build environments by id, the way gymnasium's ``make`` does.

Ids carry a version suffix. A change that alters dynamics, observations or
reward registers a new version instead of silently changing an old one, so a
run record that names ``ExcavatorDig-v0`` always means the same task.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from iron2field.envs.excavator_dig import (
    DigEnvConfig,
    DigEnvConfigV1,
    DigEnvConfigV2,
    DigEnvConfigV3,
    ExcavatorDigEnv,
)

EnvFactory = Callable[..., ExcavatorDigEnv]

_REGISTRY: dict[str, EnvFactory] = {}


def register(task_id: str, factory: EnvFactory) -> None:
    """Register ``factory`` under ``task_id``; ids are never overwritten."""
    if task_id in _REGISTRY:
        raise ValueError(f"task id already registered: {task_id}")
    _REGISTRY[task_id] = factory


def registered() -> list[str]:
    """Return the registered task ids, sorted."""
    return sorted(_REGISTRY)


def make(task_id: str, num_envs: int = 1, device: str | torch.device = "cpu",
         **overrides: Any) -> ExcavatorDigEnv:
    """Build ``num_envs`` environments of ``task_id`` on ``device``.

    Keyword overrides replace top-level fields of the environment config,
    for example ``make("ExcavatorDig-v0", 64, episode_seconds=30.0)`` or
    ``make("ExcavatorDig-v0", 64, task=DigTaskParams(person_probability=1.0))``.
    """
    try:
        factory = _REGISTRY[task_id]
    except KeyError:
        raise KeyError(f"unknown task id {task_id!r}; registered: {registered()}") from None
    return factory(num_envs=num_envs, device=device, **overrides)


def _excavator_dig_v0(num_envs: int, device: str | torch.device,
                      **overrides: Any) -> ExcavatorDigEnv:
    """Excavator dig-and-load, version 0."""
    return ExcavatorDigEnv(num_envs, DigEnvConfig(**overrides), device=device)


register("ExcavatorDig-v0", _excavator_dig_v0)


def _excavator_dig_v1(num_envs: int, device: str | torch.device,
                      **overrides: Any) -> ExcavatorDigEnv:
    """Excavator dig-and-load, version 1: v0 plus potential-based shaping."""
    return ExcavatorDigEnv(num_envs, DigEnvConfigV1(**overrides), device=device)


register("ExcavatorDig-v1", _excavator_dig_v1)



def _excavator_dig_v2(num_envs: int, device: str | torch.device,
                      **overrides: Any) -> ExcavatorDigEnv:
    """Excavator dig-and-load, version 2: v1 plus the machine-side exclusion guard."""
    return ExcavatorDigEnv(num_envs, DigEnvConfigV2(**overrides), device=device)


register("ExcavatorDig-v2", _excavator_dig_v2)


def _excavator_dig_v3(num_envs: int, device: str | torch.device,
                      **overrides: Any) -> ExcavatorDigEnv:
    """Excavator dig-and-load, version 3: v2 with the exclusion zone over the whole arm."""
    return ExcavatorDigEnv(num_envs, DigEnvConfigV3(**overrides), device=device)


register("ExcavatorDig-v3", _excavator_dig_v3)
