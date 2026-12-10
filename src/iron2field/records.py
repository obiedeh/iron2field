"""Run records: every number in this repository comes from one of these files.

A record holds the task id, lane, policy, seeds, per-episode results and the
provenance needed to reproduce it: package version, git commit and dirty
flag, torch and Python versions, device, a board label, a hash of the full
task config, and the machine model the rollout ran against (the dynamics
class and a hash and summary of its ``MachineParams``), since two plants can
share one task config.

The dirty flag counts untracked files, so an unadded source file reads dirty.
Write records under the ignored ``runs/`` folder and copy the ones to keep
into ``reports/`` afterwards; a record written inside a tracked folder marks
the next record dirty. The board label comes from ``IRON2FIELD_BOARD`` (for example
``rtx-5090-workstation``); the host name is never read.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

SCHEMA = "iron2field.run/1"


def _git(*args: str) -> str | None:
    """Run a git query in the package's checkout; None outside a checkout."""
    try:
        out = subprocess.run(["git", *args], cwd=Path(__file__).resolve().parent,
                             capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def config_hash(config: Any) -> str:
    """SHA-256 of a dataclass config serialized with sorted keys."""
    payload = json.dumps(dataclasses.asdict(config), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def params_summary(params: Any) -> dict[str, Any]:
    """Per-field values of a parameter dataclass of batched tensors.

    A field that is the same for every machine is stored as that value;
    one that varies is stored as its minimum, mean and maximum.
    """
    out: dict[str, Any] = {}
    for f in dataclasses.fields(params):
        value: torch.Tensor = getattr(params, f.name)
        if bool((value == value[:1]).all()):
            out[f.name] = value[0].tolist()
        else:
            v = value.double()
            out[f.name] = {"min": v.min(dim=0).values.tolist(),
                           "mean": v.mean(dim=0).tolist(),
                           "max": v.max(dim=0).values.tolist()}
    return out


def params_hash(params: Any) -> str:
    """SHA-256 over every machine's parameter values, field by field."""
    h = hashlib.sha256()
    for f in dataclasses.fields(params):
        value: torch.Tensor = getattr(params, f.name)
        h.update(f.name.encode())
        h.update(json.dumps(value.cpu().tolist()).encode())
    return h.hexdigest()


def machine_provenance(dynamics: Any, params: Any) -> dict[str, Any]:
    """Which plant a rollout ran against: model class and parameters."""
    cls = type(dynamics)
    return {
        "dynamics": f"{cls.__module__}.{cls.__qualname__}",
        "params_sha256": params_hash(params),
        "params": params_summary(params),
    }


def provenance(config: Any, device: torch.device, dynamics: Any = None,
               params: Any = None) -> dict[str, Any]:
    """Reproduction metadata for a run, without host identifiers."""
    from iron2field import __version__

    status = _git("status", "--porcelain")
    machine = None if dynamics is None or params is None else machine_provenance(
        dynamics, params)
    return {
        "package_version": __version__,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "device": str(device),
        "board": os.environ.get("IRON2FIELD_BOARD", "unlabelled"),
        "config_sha256": config_hash(config),
        "machine": machine,
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def summarize(values: torch.Tensor) -> dict[str, float]:
    """Mean, sample standard deviation, min and max of a 1-D tensor."""
    v = values.double()
    std = v.std(unbiased=True).item() if v.numel() > 1 else 0.0
    return {"mean": v.mean().item(), "std": std, "min": v.min().item(),
            "max": v.max().item(), "n": int(v.numel())}


def write_record(path: Path, record: dict[str, Any]) -> Path:
    """Write a record as indented JSON, creating parent folders."""
    record = {"schema": SCHEMA, **record}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path
