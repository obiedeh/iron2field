"""Command line: ``iron2field list | rollout | bench``.

``rollout`` writes a run record (see ``iron2field.records``); ``bench``
measures environment throughput. Set ``IRON2FIELD_BOARD`` to the board label
before a run that will be committed.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import torch

from iron2field import policies, registry
from iron2field.records import provenance, summarize, write_record
from iron2field.rollout import run_episodes


def _cmd_list(_: argparse.Namespace) -> int:
    """Print registered task ids."""
    for task_id in registry.registered():
        print(task_id)
    return 0


def _cmd_rollout(args: argparse.Namespace) -> int:
    """Roll out a reference policy and write a run record."""
    torch.set_num_threads(args.threads)
    env = registry.make(args.task, num_envs=args.num_envs, device=args.device)
    policy = policies.build(args.policy, env, seed=args.seed)
    prov = provenance(env.cfg, env.device, env.dynamics, env.params)
    out = run_episodes(env, policy, args.episodes, args.seed)
    episodes = out["episodes"]
    record = {
        "task_id": args.task,
        "lane": "simulation",
        "policy": args.policy,
        "seed": args.seed,
        "num_envs": args.num_envs,
        "episodes_per_env": args.episodes,
        "summary": {k: summarize(v) for k, v in episodes.items()},
        "episodes": {k: [round(x, 6) for x in v.tolist()] for k, v in episodes.items()},
        "env_steps": out["env_steps"],
        "wall_seconds": round(out["wall_seconds"], 3),
        "config": dataclasses.asdict(env.cfg),
        "provenance": prov,
    }
    out_path = Path(args.out) if args.out else Path(
        "runs") / f"{args.task}_{args.policy}_s{args.seed}.json"
    path = write_record(out_path, record)
    delivered = record["summary"]["delivered"]
    print(f"{args.policy}: delivered {delivered['mean']:.3f} m^3 per episode "
          f"(n={delivered['n']}), record {path}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    """Measure environment steps per second with seeded random actions."""
    torch.set_num_threads(args.threads)
    env = registry.make(args.task, num_envs=args.num_envs, device=args.device)
    obs, _ = env.reset(seed=0)
    policy = policies.RandomPolicy(env, seed=0)
    for _ in range(10):
        obs, *_ = env.step(policy.act(obs))
    if env.device.type == "cuda":
        torch.cuda.synchronize()
    import time

    start = time.perf_counter()
    for _ in range(args.steps):
        obs, *_ = env.step(policy.act(obs))
    if env.device.type == "cuda":
        torch.cuda.synchronize()
    wall = time.perf_counter() - start
    rate = args.steps * args.num_envs / wall
    print(f"{args.num_envs} envs x {args.steps} steps on {env.device}: "
          f"{rate:,.0f} env-steps/s ({rate * env.cfg.dt:,.0f}x real time)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for the ``iron2field`` command."""
    parser = argparse.ArgumentParser(prog="iron2field", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list registered tasks").set_defaults(func=_cmd_list)

    def common(p: argparse.ArgumentParser) -> None:
        """Options shared by rollout and bench."""
        p.add_argument("--task", default="ExcavatorDig-v0")
        p.add_argument("--num-envs", type=int, default=64)
        p.add_argument("--device", default="cpu")
        p.add_argument("--threads", type=int, default=2,
                       help="torch CPU threads (keep low on a shared machine)")

    roll = sub.add_parser("rollout", help="run a reference policy, write a run record")
    common(roll)
    roll.add_argument("--policy", default="scripted", choices=["zero", "random", "scripted"])
    roll.add_argument("--episodes", type=int, default=1, help="episodes per environment")
    roll.add_argument("--seed", type=int, default=0)
    roll.add_argument("--out", default=None,
                      help="path of the JSON run record (default: runs/<task>_<policy>_s<seed>"
                           ".json; runs/ is ignored, copy kept records into reports/)")
    roll.set_defaults(func=_cmd_rollout)

    bench = sub.add_parser("bench", help="measure environment throughput")
    common(bench)
    bench.add_argument("--steps", type=int, default=200)
    bench.set_defaults(func=_cmd_bench)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
