"""Command line: ``iron2field list | rollout | train | evaluate | compare | bench``.

``rollout`` writes a run record for a reference policy (see
``iron2field.records``); ``train`` trains PPO or SAC, saves a checkpoint and
writes the run record of its evaluation; ``evaluate`` re-evaluates a saved
checkpoint; ``compare`` applies the comparison protocol's decision rules to
evaluation records; ``bench`` measures environment throughput. Set
``IRON2FIELD_BOARD`` to the board label before a run that will be committed.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import torch

from iron2field import policies, registry
from iron2field.evaluation import safety_gate
from iron2field.records import provenance, summarize, write_record
from iron2field.rollout import run_episodes


def _cmd_list(_: argparse.Namespace) -> int:
    """Print registered task ids."""
    for task_id in registry.registered():
        print(task_id)
    return 0


PLANT_FIELDS = ("supply_pressure", "deadband", "tau", "soil_density", "soil_cohesion")
PLANT_KEYS = (*PLANT_FIELDS, "latency_steps")
DEFAULT_BOUNDS = (("tau", 3.0), ("latency_steps", 4.0))


def _plant_changes(items: list[str]) -> dict[str, float]:
    """Parse ``--plant field=value``: a factor for physical fields, steps for latency."""
    out: dict[str, float] = {}
    for key, value in _parse_sets(items).items():
        if key not in PLANT_KEYS:
            raise SystemExit(f"--plant field must be one of {PLANT_KEYS}")
        out[key] = float(value)
        if key == "latency_steps" and (out[key] < 0 or out[key] != int(out[key])):
            raise SystemExit("--plant latency_steps expects a whole number of steps")
    return out


def _make_env(args: argparse.Namespace, task: str) -> tuple[Any, dict[str, Any]]:
    """Build the task's environment, with a perturbed plant if ``--plant`` asks.

    Physical fields are multiplied by the given factor on every machine;
    ``latency_steps`` sets the command delay (and the delay line it needs).
    ``--guard-model nominal`` leaves the guard planning with the unperturbed
    machine; ``plant`` (the default) gives it the true one; ``robust`` makes
    it plan with every corner of the ``--guard-bound`` values (default: a
    spool three times slower and four steps of delay). Returns the
    environment and the record's ``plant`` entry.
    """
    from iron2field.machine.params import MachineParams
    from iron2field.machine.spec import MachineSpec
    from iron2field.records import params_hash
    from iron2field.safety.guard import corner_models

    changes = _plant_changes(getattr(args, "plant", None) or [])
    guard_model = getattr(args, "guard_model", "plant")
    bounds = (_plant_changes(getattr(args, "guard_bound", None) or [])
              or dict(DEFAULT_BOUNDS)) if guard_model == "robust" else {}
    overrides: dict[str, Any] = {}
    latency = int(changes.get("latency_steps", 0))
    line = max(latency, int(bounds.get("latency_steps", 0)))
    if line:
        overrides["machine"] = dataclasses.replace(MachineSpec(), max_latency_steps=line)
    env = registry.make(task, num_envs=args.num_envs, device=args.device, **overrides)
    nominal = MachineParams.nominal(env.cfg.machine, env.num_envs, env.device)
    plant = MachineParams.nominal(env.cfg.machine, env.num_envs, env.device)
    for key, value in changes.items():
        if key == "latency_steps":
            plant.latency_steps.fill_(latency)
        else:
            setattr(plant, key, getattr(plant, key) * value)
    env.params = plant
    entry: dict[str, Any] = {"changes": changes, "guard_model": guard_model}
    if guard_model == "robust":
        corners = corner_models(nominal, bounds)
        env.guard_params = corners
        entry["guard_bounds"] = bounds
        entry["guard_params_sha256"] = [params_hash(m) for m in corners]
    else:
        env.guard_params = nominal if guard_model == "nominal" else None
        entry["guard_params_sha256"] = params_hash(nominal if guard_model == "nominal"
                                                   else plant)
    return env, entry


def _cmd_rollout(args: argparse.Namespace) -> int:
    """Roll out a reference policy and write a run record."""
    torch.set_num_threads(args.threads)
    env, plant = _make_env(args, args.task)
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
        "gate": safety_gate(episodes),
        "episodes": {k: [round(x, 6) for x in v.tolist()] for k, v in episodes.items()},
        "env_steps": out["env_steps"],
        "wall_seconds": round(out["wall_seconds"], 3),
        "plant": plant,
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


def _parse_sets(items: list[str]) -> dict[str, str]:
    """Turn ``key=value`` strings into a dictionary."""
    out: dict[str, str] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        out[key] = value
    return out


def _cmd_train(args: argparse.Namespace) -> int:
    """Train PPO or SAC, save a checkpoint, write the evaluation's run record."""
    from iron2field.algos import runner

    torch.set_num_threads(args.threads)
    settings = runner.make_settings(args.algo, _parse_sets(args.set))
    stem = f"{args.task}_{args.algo}_t{args.seed}"
    ckpt_dir = Path(args.checkpoint_dir)
    record = runner.train_and_evaluate(
        task=args.task, algo=args.algo, seed=args.seed, env_steps=args.env_steps,
        num_envs=args.num_envs, device=args.device, settings=settings,
        checkpoint=ckpt_dir / f"{stem}.pt", validate_every=args.validate_every,
        val_envs=args.val_envs, eval_envs=args.eval_envs, protocol=args.protocol,
        start_bank_probability=args.start_bank_prob, start_bank_seed=args.start_bank_seed,
        start_bank_stratify=args.start_bank_stratify, select=args.select,
        select_max_violation=args.select_max_violation,
        val_seed=args.val_seed, eval_seed=args.eval_seed)
    out_path = Path(args.out) if args.out else Path("runs") / f"{stem}_s{args.eval_seed}.json"
    path = write_record(out_path, record)
    if record["summary"] is None:
        print(f"{args.algo} seed {args.seed}: trained, not evaluated, record {path}")
        return 0
    delivered = record["summary"]["delivered"]["mean"]
    gate = "passes" if record["gate"]["passes"] else "fails"
    print(f"{args.algo} seed {args.seed}: delivered {delivered:.3f} m^3 per episode, "
          f"gate {gate}, record {path}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    """Evaluate a saved checkpoint, print its summary and gate, optionally record it.

    ``--task`` evaluates on another version of the task than the one the
    checkpoint was trained on (for example without the guard); it must keep
    the observation and action sizes.
    """
    import json

    from iron2field.algos import runner

    torch.set_num_threads(args.threads)
    agent, meta = runner.load_checkpoint(Path(args.checkpoint), args.device)
    task = args.task or meta["task_id"]
    env, plant = _make_env(args, task)
    if (env.observation_shape[0], env.action_shape[0]) != (meta["obs_dim"], meta["act_dim"]):
        raise SystemExit(f"{task} does not match the checkpoint's observation and action sizes")
    prov = provenance(env.cfg, env.device, env.dynamics, env.params)
    out = runner.evaluate(agent, task, args.device, args.num_envs, args.seed, env=env)
    episodes = out["episodes"]
    print(json.dumps({"algo": meta["algo"], "training_seed": meta["training_seed"],
                      "trained_on": meta["task_id"], "evaluated_on": task,
                      "delivered": summarize(episodes["delivered"]),
                      "gate": safety_gate(episodes)}, indent=2))
    if args.out:
        record = {
            "task_id": task,
            "lane": "simulation",
            "policy": meta["algo"],
            "seed": args.seed,
            "num_envs": args.num_envs,
            "episodes_per_env": 1,
            "summary": {k: summarize(v) for k, v in episodes.items()},
            "gate": safety_gate(episodes),
            "episodes": {k: [round(x, 6) for x in v.tolist()] for k, v in episodes.items()},
            "env_steps": out["env_steps"],
            "wall_seconds": round(out["wall_seconds"], 3),
            "checkpoint": {"file": Path(args.checkpoint).name,
                           "trained_on": meta["task_id"],
                           "training_seed": meta["training_seed"],
                           "env_steps": meta["env_steps"]},
            "plant": plant,
            "config": dataclasses.asdict(env.cfg),
            "provenance": prov,
        }
        write_record(Path(args.out), record)
    return 0


EVALUATION_SEEDS = (1000,)


def _cmd_scene(args: argparse.Namespace) -> int:
    """Write one recorded episode as world-frame poses (JSON) for a renderer."""
    from iron2field.replay import scene_frames

    replay = torch.load(args.replay, map_location="cpu", weights_only=False)
    scene = scene_frames(replay, args.env)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scene))
    print(f"{scene['policy']} seed {scene['seed']} env {args.env}: "
          f"{len(scene['swing'])} steps, scene {out}")
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    """Record every step of one episode per environment, for rendering."""
    from iron2field.replay import record_episode, save_replay

    if args.seed in EVALUATION_SEEDS and not args.allow_evaluation_seed:
        raise SystemExit(f"seed {args.seed} is a protocol evaluation seed; replays use "
                         "development seeds (pass --allow-evaluation-seed to override)")
    torch.set_num_threads(args.threads)
    if args.checkpoint:
        from iron2field.algos import runner
        from iron2field.algos.common import DeterministicPolicy

        agent, meta = runner.load_checkpoint(Path(args.checkpoint), args.device)
        policy_name = f"{meta['algo']}:{Path(args.checkpoint).name}"
    env, plant = _make_env(args, args.task)
    policy = (DeterministicPolicy(agent) if args.checkpoint  # type: ignore[arg-type]
              else policies.build(args.policy, env, seed=args.seed))
    if not args.checkpoint:
        policy_name = args.policy
    replay = record_episode(env, policy, args.seed)
    meta_out = {"task_id": args.task, "policy": policy_name, "seed": args.seed,
                "num_envs": args.num_envs, "dt": env.cfg.dt, "plant": plant,
                "config": dataclasses.asdict(env.cfg),
                "provenance": provenance(env.cfg, env.device, env.dynamics, env.params)}
    path = save_replay(Path(args.out), replay, meta_out)
    delivered = replay["episode"]["delivered"].mean().item()
    print(f"{policy_name}: {env.max_steps} steps x {args.num_envs} episodes, "
          f"delivered {delivered:.3f} m^3 per episode, replay {path}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Apply the comparison protocol's decision rules to evaluation records."""
    from iron2field.compare import compare, load, to_markdown

    result = compare(load([Path(p) for p in args.records]), rules=args.rules)
    print(to_markdown(result), end="")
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

    def plant_options(p: argparse.ArgumentParser) -> None:
        """Options that test a policy and guard against a different machine."""
        p.add_argument("--plant", action="append", default=[], metavar="FIELD=VALUE",
                       help="perturb the machine: a factor on supply_pressure, deadband, "
                            "tau, soil_density or soil_cohesion, or latency_steps=N")
        p.add_argument("--guard-model", choices=["plant", "nominal", "robust"],
                       default="plant",
                       help="the machine the guard plans with: the true one (default), "
                            "the nominal one, or every corner of --guard-bound")
        p.add_argument("--guard-bound", action="append", default=[], metavar="FIELD=VALUE",
                       help="worst value the robust guard plans for, as for --plant "
                            "(default: tau=3 and latency_steps=4)")

    roll = sub.add_parser("rollout", help="run a reference policy, write a run record")
    common(roll)
    roll.add_argument("--policy", default="scripted", choices=["zero", "random", "scripted"])
    roll.add_argument("--episodes", type=int, default=1, help="episodes per environment")
    roll.add_argument("--seed", type=int, default=0)
    plant_options(roll)
    roll.add_argument("--out", default=None,
                      help="path of the JSON run record (default: runs/<task>_<policy>_s<seed>"
                           ".json; runs/ is ignored, copy kept records into reports/)")
    roll.set_defaults(func=_cmd_rollout)

    train = sub.add_parser("train", help="train PPO or SAC and write a run record")
    common(train)
    train.set_defaults(num_envs=4096, device="cuda")
    train.add_argument("--algo", required=True, choices=["ppo", "sac"])
    train.add_argument("--seed", type=int, default=0, help="training seed")
    train.add_argument("--env-steps", type=int, default=100_000_000)
    train.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="override a protocol setting (recorded with its hash)")
    train.add_argument("--validate-every", type=int, default=10_000_000)
    train.add_argument("--val-envs", type=int, default=200)
    train.add_argument("--eval-envs", type=int, default=1000,
                       help="evaluation scenarios on seed 1000; 0 skips evaluation (pilot)")
    train.add_argument("--protocol", default=None,
                       help="protocol label stored in the record, e.g. ppo_vs_sac_v0")
    train.add_argument("--start-bank-prob", type=float, default=0.0,
                       help="share of training episodes started from scripted-cycle states")
    train.add_argument("--start-bank-seed", type=int, default=3000,
                       help="scenario seed of the start-state bank")
    train.add_argument("--start-bank-stratify", action="store_true",
                       help="draw bank starts evenly across scripted-cycle phases")
    train.add_argument("--select", default="final", choices=["final", "gated_best"],
                       help="checkpoint to keep: last update, or best gate-passing "
                            "validation point")
    train.add_argument("--select-max-violation", type=float, default=None,
                       help="with gated_best, also require at most this fraction of "
                            "validation episodes with a violation")
    train.add_argument("--val-seed", type=int, default=2000, help="validation scenario seed")
    train.add_argument("--eval-seed", type=int, default=1000, help="evaluation scenario seed")
    train.add_argument("--checkpoint-dir", default="runs/checkpoints")
    train.add_argument("--out", default=None,
                       help="run record path "
                            "(default: runs/<task>_<algo>_t<seed>_s<eval-seed>.json)")
    train.set_defaults(func=_cmd_train)

    ev = sub.add_parser("evaluate", help="evaluate a saved checkpoint")
    common(ev)
    ev.set_defaults(num_envs=1000, task=None)
    ev.add_argument("--checkpoint", required=True)
    ev.add_argument("--out", default=None, help="write a run record to this path")
    plant_options(ev)
    ev.add_argument("--seed", type=int, default=1000, help="evaluation seed")
    ev.set_defaults(func=_cmd_evaluate)

    rep = sub.add_parser("replay", help="record every step of episodes, for rendering")
    common(rep)
    rep.set_defaults(num_envs=8)
    rep.add_argument("--policy", default="scripted", choices=["zero", "random", "scripted"])
    rep.add_argument("--checkpoint", default=None, help="replay a trained policy instead")
    rep.add_argument("--seed", type=int, default=2600, help="scenario seed (development)")
    rep.add_argument("--allow-evaluation-seed", action="store_true",
                     help="permit a protocol evaluation seed (not for footage)")
    rep.add_argument("--out", required=True, help="output file (.pt)")
    plant_options(rep)
    rep.set_defaults(func=_cmd_replay)

    scn = sub.add_parser("scene", help="one replayed episode as world-frame poses for rendering")
    scn.add_argument("--replay", required=True, help="replay file from `iron2field replay`")
    scn.add_argument("--env", type=int, default=0, help="which environment's episode")
    scn.add_argument("--out", required=True, help="path of the JSON scene")
    scn.set_defaults(func=_cmd_scene)

    cmp_ = sub.add_parser("compare", help="apply the protocol's decision rules to records")
    cmp_.add_argument("records", nargs="+", help="evaluation run records (JSON)")
    cmp_.add_argument("--rules", default="v0", choices=["v0", "v3"],
                      help="decision rules: v0 (protocols v0 to v2) or v3 (each run, "
                           "not the mean, reaches 90 %% of the reference)")
    cmp_.set_defaults(func=_cmd_compare)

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
