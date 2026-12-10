"""Run records: every number in this repository comes from one of these files.

A record holds the task id, lane, policy, seeds, per-episode results and the
provenance needed to reproduce it: package version, git commit and dirty
flag, torch and Python versions, device, a board label and a hash of the full
task config. The board label comes from ``IRON2FIELD_BOARD`` (for example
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


def provenance(config: Any, device: torch.device) -> dict[str, Any]:
    """Reproduction metadata for a run, without host identifiers."""
    from iron2field import __version__

    status = _git("status", "--porcelain")
    return {
        "package_version": __version__,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "device": str(device),
        "board": os.environ.get("IRON2FIELD_BOARD", "unlabelled"),
        "config_sha256": config_hash(config),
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
