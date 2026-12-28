"""Export recorded episodes for the interactive 3D replay page (site/replay3d).

    python tools/render/export_web.py --replay replay.pt --env 15 \
        --name sac-guard-ep15 --label "Trained policy (SAC) with guard"
    python tools/render/export_web.py --replay replay.pt --pick worst \
        --name sac-guard-worst --label "Trained policy (SAC), worst of 64"

Reads a file from ``iron2field replay`` and writes one compact JSON per episode
plus an entry in ``episodes.json``, which the page's episode menu is built from.
The layout is the one ``check_replay.py`` reads. Body poses come from the
environment's own kinematics, so the page, the Isaac Sim renders and the
simulator agree on where the arm was.

The export checks itself and refuses to write when the recording does not say
where it came from, per-step values do not add up to the totals the environment
reported, link lengths do not match the machine, or a joint leaves its limits.
Missing provenance is never filled in here: the run has to be recorded again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from check_replay import check_replay

from iron2field.replay import scene_frames
from iron2field.safety.clearance import LINKS

SITE = Path(__file__).resolve().parents[2] / "site" / "replay3d"
META = ("run_id", "steps", "conventions", "joints", "recorded", "not_simulated", "provenance")
DRAWN = [
    "drawn on the page: machine, truck and worker bodies, cylinders and pins",
    "drawn on the page: terrain, trees, sky and light",
    "drawn on the page: soil grains, the heap in the bucket and the pile in the truck, "
    "sized by the recorded volumes",
    "drawn on the page: the worker's small idle sway",
]
RULES = {
    "typical": "delivered volume closest to the median of the recording",
    "worst": "least delivered volume of the recording",
    "shown": "the episode used publicly",
}


def pick_episode(replay: dict[str, Any], role: str) -> int:
    """Environment of the typical or worst episode; a tie goes to the lowest number."""
    delivered = replay["episode"]["delivered"].double()
    if role == "worst":
        return int(delivered.argmin())
    return int((delivered - delivered.quantile(0.5)).abs().argmin())


def runs_of(active: list[bool]) -> list[tuple[int, int]]:
    """First step and one past the last step of every unbroken run of True."""
    edges = [i for i in range(len(active) + 1)
             if (i < len(active) and active[i]) != (i > 0 and active[i - 1])]
    return list(zip(edges[::2], edges[1::2], strict=True))


def turn(swing: float, pitch: float) -> list[float]:
    """Quaternion (w, x, y, z): pitch the link up in the arm's plane, then swing it."""
    cz, sz = math.cos(swing / 2), math.sin(swing / 2)
    cy, sy = math.cos(pitch / 2), math.sin(pitch / 2)
    return [round(v, 5) for v in (cz * cy, sz * sy, -cz * sy, sz * cy)]


def far_end(position: list[float], q: list[float], length: float) -> list[float]:
    """World point ``length`` along a body's own x axis."""
    w, x, y, z = q
    axis = (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
    return [p + length * a for p, a in zip(position, axis, strict=True)]


def body_tracks(points: list[Any], angles: list[list[float]],
                lengths: list[float]) -> dict[str, dict[str, list[list[float]]]]:
    """Pose of the house and each link at every step, checked against the link ends.

    A link's origin is its inner pin and its x axis runs to its outer pin; the
    house turns about the swing axis at ground level.
    """
    bodies: dict[str, dict[str, list[list[float]]]] = {
        name: {"position": [], "orientation": []} for name in ("house", *LINKS)}
    for step, (swing, *q) in zip(points, angles, strict=True):
        bodies["house"]["position"].append([0, 0, 0])
        bodies["house"]["orientation"].append(turn(swing, 0.0))
        for k, name in enumerate(LINKS):
            position, turned = [round(v, 4) for v in step[k]], turn(swing, sum(q[:k + 1]))
            bodies[name]["position"].append(position)
            bodies[name]["orientation"].append(turned)
            gap = math.dist(far_end(position, turned, lengths[k]), step[k + 1])
            if gap > 1e-3:
                raise ValueError(f"link length or angle of the {name} is off by {gap:.4f} m")
    return bodies


def find_events(scene: dict[str, Any], replay: dict[str, Any], env: int) -> list[dict[str, Any]]:
    """Guard braking, dumping, spilling, zone violations and truck contacts, in time order."""
    dt, events = scene["dt"], []

    def add(kind: str, active: list[bool], body: Any, outcome: Any) -> None:
        """Add one event per unbroken run of active steps."""
        for a, b in runs_of(active):
            events.append({"type": kind, "start": round(a * dt, 4), "end": round(b * dt, 4),
                           "body": body(a), "outcome": outcome(a, b)})

    nearest = replay["link_clearance"][:, env].argmin(dim=-1).tolist()
    inside = scene["violation"]
    add("guard_brake", scene["guard_braked"], lambda a: LINKS[nearest[a]],
        lambda a, b: "zone entered" if any(inside[a:b]) else "arm stayed outside the zone")
    for kind, key in (("delivery", "delivered"), ("spill", "spilled")):
        volume = scene[key]
        add(kind, [v > 0 for v in volume], lambda a: "bucket",
            lambda a, b, v=volume: f"{sum(v[a:b]):.4f} m^3")
    add("zone_violation", inside, lambda a: LINKS[nearest[a]], lambda a, b: "arm inside the zone")
    add("truck_contact", replay["truck_contact"][:, env].tolist(), lambda a: "bucket",
        lambda a, b: "bucket below the truck's rim")
    return sorted(events, key=lambda e: (e["start"], e["type"]))


def check_totals(scene: dict[str, Any], replay: dict[str, Any], env: int) -> dict[str, Any]:
    """Return the environment's own totals, after the steps are shown to add up to them."""
    total = {k: float(v[env]) for k, v in replay["episode"].items()}
    steps = {"delivered": sum(scene["delivered"]), "spilled": sum(scene["spilled"]),
             "guard_steps": sum(map(bool, scene["guard_braked"])),
             "violation_steps": sum(map(bool, scene["violation"])),
             "truck_contacts": int(replay["truck_contact"][:, env].sum())}
    for key, value in steps.items():
        if not math.isclose(value, total[key], abs_tol=1e-3):
            raise ValueError(f"per-step {key} {value:.4f} != episode {total[key]:.4f}")
    outcome: dict[str, Any] = {k: round(total[k], 4) for k in ("delivered", "spilled")}
    outcome |= {k: int(total[k]) for k in ("guard_steps", "violation_steps", "truck_contacts")}
    if scene["person"]["present"]:
        outcome["min_arm_clearance"] = round(total["min_arm_clearance"], 4)
    return outcome


def export_episode(replay: dict[str, Any], env_index: int, role: str = "shown") -> dict[str, Any]:
    """Return one episode in the layout ``check_replay.py`` reads, after checking it."""
    meta = replay["meta"]
    gaps = [k for k in META if not meta.get(k)]
    if gaps:
        raise ValueError(f"the recording has no {', '.join(gaps)}: record the run again")
    scene, machine = scene_frames(replay, env_index), meta["config"]["machine"]
    outcome = check_totals(scene, replay, env_index)

    q = replay["q"][:, env_index].double()
    low, high = (torch.tensor(machine[k], dtype=torch.float64) for k in ("joint_low", "joint_high"))
    if bool(((q < low - 1e-5) | (q > high + 1e-5)).any()):
        raise ValueError("a joint leaves its limits")
    angles = [[s, *row] for s, row in zip(scene["swing"], q.tolist(), strict=True)]
    lengths = [scene["geometry"][f"{name}_length"] for name in LINKS]
    load = replay["pressure_fraction"][:, env_index].double().amax(dim=-1).tolist()
    present, site = scene["person"]["present"], scene["site"]
    objects = [{"name": "trench", "half_angle": site["dig_half_angle"]},
               {"name": "truck", "angle": site["truck_angle"],
                "half_angle": site["truck_half_angle"], "radius": site["truck_radius"],
                "height": site["truck_height"]}]
    if present:
        objects += [{"name": "worker", "position": [*scene["person"]["xy"], 0],
                     "height": scene["task"]["person_height"]},
                    {"name": "exclusion_zone", "position": [*scene["person"]["xy"], 0],
                     "radius": scene["task"]["exclusion_radius"]}]
    episode = {
        "schema": "iron2field.replay3d/2", "run_id": meta["run_id"], "lane": meta["lane"],
        "task": scene["task_id"], "policy": scene["policy"], "seed": scene["seed"],
        "episode": env_index,
        "selection": {"role": role, "rule": RULES[role], "episodes_recorded": meta["num_envs"]},
        "provenance": meta["provenance"], "conventions": meta["conventions"],
        "steps": meta["steps"],
        "outcome": outcome,
        "events": find_events(scene, replay, env_index),
        "scene": {"objects": objects, "assets": [], "site": site, "person": scene["person"],
                  "zone": scene["task"],
                  "machine": {"geometry": scene["geometry"],
                              "bucket_capacity": machine["bucket_capacity"],
                              "joint_low": machine["joint_low"],
                              "joint_high": machine["joint_high"], "swing_limit": None}},
        "recorded": meta["recorded"], "not_simulated": [*meta["not_simulated"], *DRAWN],
        "joints": {**meta["joints"], "positions": [[round(v, 5) for v in a] for a in angles]},
        "bodies": body_tracks(scene["joints"], angles, lengths),
        "state": {
            "fill": [round(v, 4) for v in scene["fill"]],
            "clearance": [None if v is None else round(v, 4) for v in scene["clearance"]],
            "guard_braked": [int(v) for v in scene["guard_braked"]],
            "violation": [int(v) for v in scene["violation"]],
            "delivered": [round(v, 5) for v in scene["delivered"]],
            "spilled": [round(v, 5) for v in scene["spilled"]],
            "peak_load": [round(v, 3) for v in load],
        },
    }
    problems = check_replay(episode)
    if problems:
        raise ValueError("; ".join(problems))
    return episode


def main() -> None:
    """Export one episode and list it in the page's episode menu."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replay", required=True, help="file from `iron2field replay`")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--env", type=int, help="the environment whose episode is shown publicly")
    which.add_argument("--pick", choices=["typical", "worst"], help="choose it by the written rule")
    ap.add_argument("--name", required=True, help="file name without extension")
    ap.add_argument("--label", required=True, help="text shown in the episode menu")
    ap.add_argument("--first", action="store_true", help="make it the page's opening episode")
    ap.add_argument("--out", type=Path, default=SITE, help="folder of the replay page")
    args = ap.parse_args()

    source = Path(args.replay)
    replay = torch.load(source, map_location="cpu", weights_only=False)
    env = args.env if args.pick is None else pick_episode(replay, args.pick)
    episode = export_episode(replay, env, args.pick or "shown")
    episode["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    folder = args.out / "episodes"
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(episode, separators=(",", ":")) + "\n"
    if len(text) >= 1_000_000:
        raise SystemExit(f"{args.name} is {len(text)} bytes; a committed episode stays under 1 MB")
    (folder / f"{args.name}.json").write_text(text)

    index = args.out / "episodes.json"
    entries = json.loads(index.read_text()) if index.exists() else []
    entries = [e for e in entries if e["name"] != args.name]
    entries.insert(0 if args.first else len(entries), {"name": args.name, "label": args.label})
    index.write_text("[\n" + ",\n".join(json.dumps(e) for e in entries) + "\n]\n")
    print(f"{args.name}: environment {env}, {episode['steps']} steps, "
          f"{len(episode['events'])} events, {len(text)} bytes, {episode['outcome']}")


if __name__ == "__main__":
    main()
