"""Export recorded episodes for the interactive 3D replay page (site/replay3d).

    python tools/render/export_web.py --replay replay.pt --env 15 \
        --name sac-guard-ep15 --label "Trained policy (SAC) with guard"

Reads a file from ``iron2field replay`` and writes one compact JSON per episode
plus an entry in ``episodes.json``, which the page's episode menu is built from.
Poses come from ``scene_frames``, so the page, the Isaac Sim renders and the
simulator agree on where the arm was. The replay's provenance is carried along,
with the SHA-256 of the source file, so a view can be traced to its run.

The export checks itself before writing: per-step delivery must add up to the
episode total that the environment reported, and link lengths must match the
machine's geometry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from iron2field.replay import scene_frames

SITE = Path(__file__).resolve().parents[2] / "site" / "replay3d"


def export_episode(replay: dict[str, Any], env_index: int) -> dict[str, Any]:
    """Return one episode as rounded lists, after checking it against its totals."""
    scene = scene_frames(replay, env_index)
    total = float(replay["episode"]["delivered"][env_index])
    if not math.isclose(sum(scene["delivered"]), total, abs_tol=1e-3):
        raise ValueError(f"per-step delivery {sum(scene['delivered']):.4f} != episode {total:.4f}")
    lengths = [scene["geometry"][k] for k in ("boom_length", "stick_length", "bucket_length")]
    for points in scene["joints"][:: max(1, len(scene["joints"]) // 50)]:
        for a, b, length in zip(points[:-1], points[1:], lengths, strict=True):
            if not math.isclose(math.dist(a, b), length, abs_tol=1e-3):
                raise ValueError(f"link length {math.dist(a, b):.4f} != {length}")
    keep = {k: scene[k] for k in ("dt", "task_id", "policy", "seed", "env_index", "geometry",
                                  "site", "task", "person")}
    return {
        "schema": "iron2field.replay3d/1", "lane": "simulation",
        "units": "m, s, rad", "frame": "right-handed, z up, origin on the swing axis at grade",
        **keep,
        "bucket_capacity": replay["meta"]["config"]["machine"]["bucket_capacity"],
        "totals": {"delivered": round(total, 4), "spilled": round(sum(scene["spilled"]), 4),
                   "guard_steps": sum(map(bool, scene["guard_braked"])),
                   "violation_steps": sum(map(bool, scene["violation"]))},
        "provenance": replay["meta"].get("provenance", {}),
        "joints": [[round(v, 4) for p in step for v in p] for step in scene["joints"]],
        "swing": [round(v, 5) for v in scene["swing"]],
        "fill": [round(v, 4) for v in scene["fill"]],
        "clearance": [None if v is None else round(v, 4) for v in scene["clearance"]],
        "guard_braked": [int(v) for v in scene["guard_braked"]],
        "violation": [int(v) for v in scene["violation"]],
        "delivered": [round(v, 5) for v in scene["delivered"]],
        "spilled": [round(v, 5) for v in scene["spilled"]],
    }


def main() -> None:
    """Export one episode and list it in the page's episode menu."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replay", required=True, help="file from `iron2field replay`")
    ap.add_argument("--env", type=int, required=True, help="which environment's episode")
    ap.add_argument("--name", required=True, help="file name without extension")
    ap.add_argument("--label", required=True, help="text shown in the episode menu")
    ap.add_argument("--first", action="store_true", help="make it the page's opening episode")
    ap.add_argument("--out", type=Path, default=SITE, help="folder of the replay page")
    args = ap.parse_args()

    source = Path(args.replay)
    episode = export_episode(torch.load(source, map_location="cpu", weights_only=False), args.env)
    episode["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    folder = args.out / "episodes"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{args.name}.json").write_text(json.dumps(episode, separators=(",", ":")) + "\n")

    index = args.out / "episodes.json"
    entries = json.loads(index.read_text()) if index.exists() else []
    entries = [e for e in entries if e["name"] != args.name]
    entries.insert(0 if args.first else len(entries), {"name": args.name, "label": args.label})
    index.write_text("[\n" + ",\n".join(json.dumps(e) for e in entries) + "\n]\n")
    print(f"{args.name}: {len(episode['swing'])} steps, {episode['totals']}")


if __name__ == "__main__":
    main()
