"""Check a simulation replay file against standards/simulation-replay.md.

    python tools/replay/check_replay.py replay.json [--report report.json]
        [--tolerance 0.001] [--showcase]

A 3D view or a video can only prove what the run recorded, so a replay is
checked before it is used. The checker names every missing or empty required
field, confirms that every track has one row per control step, and compares the
replay's totals with the report that quotes them. It needs only the standard
library, never the simulator. It exits 1 when any check fails.

Link lengths depend on the machine and are tested in each repository.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

IDENTITY = ("schema", "run_id", "lane", "task", "policy", "seed", "episode")
PROVENANCE = ("git_commit", "git_dirty", "config_sha256", "simulator", "simulator_version",
              "board", "started_utc")
CONVENTIONS = ("length", "angle", "time", "up_axis", "handedness", "origin",
               "quaternion_order", "dt")
EVENT = ("type", "start", "end", "body", "outcome")
SENSOR = ("name", "pose", "field_of_view", "range", "rate")
ASSET = ("path", "sha256", "licence")
SHOWCASE_BYTES = 1_000_000


def is_empty(value: Any) -> bool:
    """True for a value that says nothing; 0 and False are real values."""
    return value is None or (isinstance(value, (str, list, dict)) and not value)


def is_number(value: Any) -> bool:
    """True for a finite int or float, not a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def missing(holder: Any, keys: tuple[str, ...], where: str) -> list[str]:
    """Name each required key that is absent or empty."""
    if not isinstance(holder, dict):
        return [f"{where or 'file'}: missing or not an object"]
    prefix = f"{where}." if where else ""
    return [f"{prefix}{key}: missing or empty" for key in keys if is_empty(holder.get(key))]


def check_rows(rows: Any, steps: Any, width: int, where: str) -> list[str]:
    """Check one row per step, each with `width` finite numbers."""
    if not isinstance(rows, list) or not rows:
        return [f"{where}: missing or empty"]
    problems = []
    if len(rows) != steps:
        problems.append(f"{where}: {len(rows)} rows for {steps} steps")
    for i, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != width or not all(map(is_number, row)):
            problems.append(f"{where}: row {i} is not {width} finite numbers")
            break
    return problems


def check_bodies(replay: dict[str, Any]) -> list[str]:
    """Every moving body has a position and a unit quaternion at every step."""
    bodies = replay.get("bodies")
    if not isinstance(bodies, dict) or not bodies:
        return ["bodies: missing or empty"]
    problems = []
    for name, track in bodies.items():
        track = track if isinstance(track, dict) else {}
        problems += check_rows(track.get("position"), replay.get("steps"), 3, f"bodies.{name}.position")
        where = f"bodies.{name}.orientation"
        turns = check_rows(track.get("orientation"), replay.get("steps"), 4, where)
        if not turns and any(abs(math.hypot(*q) - 1) > 1e-2 for q in track["orientation"]):
            turns = [f"{where}: not unit quaternions"]
        problems += turns
    return problems


def check_joints(replay: dict[str, Any]) -> list[str]:
    """Joints are recorded, or their absence is explained."""
    if "joints" not in replay:
        return ["joints: missing (use null and explain it in not_simulated)"]
    joints = replay["joints"]
    if joints is None:
        return [] if replay.get("not_simulated") else ["joints: null with no reason in not_simulated"]
    problems = missing(joints, ("names",), "joints")
    if problems:
        return problems
    names = joints["names"]
    problems += missing(joints.get("description"), ("path", "sha256"), "joints.description")
    rows = check_rows(joints.get("positions"), replay.get("steps"), len(names), "joints.positions")
    limits = joints.get("limits")
    if limits is not None and not rows:
        if check_rows(limits, len(names), 2, "joints.limits"):
            rows = [f"joints.limits: need one low and high pair for each of {len(names)} joints"]
        else:
            for j, (name, (low, high)) in enumerate(zip(names, limits)):
                if any(not low - 1e-3 <= row[j] <= high + 1e-3 for row in joints["positions"]):
                    rows.append(f"joints.positions: {name} leaves its limits")
    return problems + rows


def check_lists(replay: dict[str, Any]) -> list[str]:
    """Check events, sensors, state and scene."""
    problems = []
    events = replay.get("events")
    if not isinstance(events, list):
        problems.append("events: missing (use an empty list when nothing happened)")
    else:
        for i, event in enumerate(events):
            gaps = missing(event, EVENT, f"events[{i}]")
            problems += gaps
            if not gaps and not (is_number(event["start"]) and is_number(event["end"])
                                 and event["start"] <= event["end"]):
                problems.append(f"events[{i}]: start and end are not times in order")
    for i, sensor in enumerate(replay.get("sensors") or []):
        problems += missing(sensor, SENSOR, f"sensors[{i}]")
    for name, values in (replay.get("state") or {}).items():
        if not isinstance(values, list) or len(values) != replay.get("steps"):
            problems.append(f"state.{name}: needs one value per step")
    scene = replay.get("scene")
    if not isinstance(scene, dict):
        return [*problems, "scene: missing or not an object"]
    problems += missing(scene, ("objects",), "scene")
    if not isinstance(scene.get("assets"), list):
        problems.append("scene.assets: missing (use an empty list when every shape is built from code)")
    for i, asset in enumerate(scene.get("assets") or []):
        problems += missing(asset, ASSET, f"scene.assets[{i}]")
    return problems


def check_replay(replay: Any) -> list[str]:
    """Return every problem found in one replay."""
    problems = missing(replay, IDENTITY, "")
    if not isinstance(replay, dict):
        return problems
    if replay.get("lane") not in (None, "", "simulation", "physical"):
        problems.append("lane: must be simulation or physical")
    provenance = replay.get("provenance")
    problems += missing(provenance, PROVENANCE, "provenance")
    if isinstance(provenance, dict) and "checkpoint_sha256" not in provenance:
        problems.append("provenance.checkpoint_sha256: missing (use null when no trained policy ran)")
    conventions = replay.get("conventions")
    problems += missing(conventions, CONVENTIONS, "conventions")
    if isinstance(conventions, dict) and not is_empty(conventions.get("dt")):
        if not is_number(conventions["dt"]) or conventions["dt"] <= 0:
            problems.append("conventions.dt: must be a positive number")
    steps = replay.get("steps")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        problems.append("steps: must be a positive whole number")
    problems += check_bodies(replay) + check_joints(replay) + check_lists(replay)
    problems += missing(replay, ("outcome", "recorded"), "")
    if not isinstance(replay.get("not_simulated"), list):
        problems.append("not_simulated: missing (use an empty list when nothing is drawn)")
    return problems


def check_report(replay: dict[str, Any], report: dict[str, Any], tolerance: float) -> list[str]:
    """Compare each outcome total with the same key in the report."""
    problems = []
    for key, value in (replay.get("outcome") or {}).items():
        if key not in report:
            problems.append(f"outcome.{key}: not in the report")
            continue
        quoted = report[key]
        same = (abs(value - quoted) <= tolerance if is_number(value) and is_number(quoted)
                else value == quoted)
        if not same:
            problems.append(f"outcome.{key}: replay {value}, report {quoted}")
    return problems


def main(argv: list[str] | None = None) -> int:
    """Check one file and print what is wrong with it."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("replay", type=Path)
    parser.add_argument("--report", type=Path, help="JSON object with the totals the report quotes")
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--showcase", action="store_true",
                        help="also apply the rules for an episode committed to git")
    args = parser.parse_args(argv)
    replay = json.loads(args.replay.read_text(encoding="utf-8"))
    problems = check_replay(replay)
    if isinstance(replay, dict):
        if args.report:
            report = json.loads(args.report.read_text(encoding="utf-8"))
            problems += check_report(replay, report, args.tolerance)
        if args.showcase:
            problems += missing(replay, ("source_sha256",), "")
            if args.replay.stat().st_size >= SHOWCASE_BYTES:
                problems.append("file: a committed episode must be under 1 MB")
    for problem in problems:
        print(problem)
    print(f"{args.replay.name}: {f'{len(problems)} problems' if problems else 'valid replay'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
