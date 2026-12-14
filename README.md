<div align="center">

# iron2field

**Learned control for heavy hydraulic machines, judged by what survives transfer, not by what scores in training.**

[![ci](https://github.com/obiedeh/iron2field/actions/workflows/ci.yml/badge.svg)](https://github.com/obiedeh/iron2field/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![Typed](https://img.shields.io/badge/typing-mypy%20strict-informational)

</div>

A policy that scores well in simulation has not moved any dirt yet. iron2field is built to train and evaluate control for excavators and to ask of every result: how much of the score survives a machine the policy was not trained on, and why the rest was lost.

There is no real machine here. The planned stand-in for the field is a held-out simulated plant whose dynamics the training model cannot represent, so every transfer result in this repository will be sim-to-sim and will say so. It applies the method of [Bench2Field](https://github.com/obiedeh/bench2field), budgets written before the run and the gap measured rather than assumed, to learned control for large hydraulic machines.

> [!NOTE]
> **Status, 2026-12-12.** The first task, `ExcavatorDig-v0`, is implemented and tested, and PPO and SAC learners are implemented. The first study's pilots ran under three protocols (v0, the shaped v1, and v2 with a start curriculum and squashed PPO): no learner delivered material from the task's starts in 100 million steps (issues 10, 11 and 13). Under protocol v3 (2026-12-11; action hold, phase-stratified curriculum starts, gate-filtered checkpoint selection) SAC delivered 8.28 to 8.41 m^3 per episode on all three confirmatory seeds against the scripted reference's 2.907, which itself fails the safety gate, but one SAC run failed the gate by one episode in 1,000, so by the rules fixed before the runs neither algorithm beats the reference (issue 16); PPO delivered on one seed of three (issue 14). Under protocol v4 (`ExcavatorDig-v2`, the same learners with a machine-side guard between them and the valves, fresh seeds), **SAC plus guard beats the scripted reference**: 8.73, 8.76 and 8.74 m^3 per episode on evaluation seed 1000, three times the reference, with no violation episode in 3,000, and ranks above PPO plus guard on every seed (p = 0.10 at n = 3). PPO plus guard delivered 3.98 and 3.84 on two seeds and nothing on the third. Without the guard the same SAC checkpoints have violation episodes of 0.4 to 3.0 % on a development seed, so the result is for the policy and the guard together. **The v2 zone covers the bucket tip only:** measured afterwards over the whole arm, the same SAC policies put the stick or bucket body inside the zone in 40 to 50 % of episodes (nearly every episode with a person), while the scripted cycle under the same guard does not (issue 17). `ExcavatorDig-v3` applies the zone to the whole arm; the v4 policies run there unretrained deliver 4.46 to 5.02 m^3 with no arm violation. Under protocol v5 (`ExcavatorDig-v3`, the zone over the whole arm, fresh seeds, 2026-12-12), **SAC plus whole-arm guard beats the scripted reference**: 8.45, 8.55 and 8.27 m^3 per episode on evaluation seed 1000, with no part of the arm in the zone in 3,000 episodes and the guard braking 1.3 to 3.5 steps per episode; PPO plus guard delivered 8.06, 3.94 and 0 (p = 0.10 for SAC at n = 3). Without the guard the same SAC policies keep the arm clear in 98.9 to 99.7 % of episodes (the v4 policies: 50.5 to 58.5 %), so the claim is still for learner plus guard. What is not established is listed in [NOT_CLAIMED.md](NOT_CLAIMED.md).

An EmbodiedEdge project.

Project page: [`site/`](site/index.html), the v5 result with figures built from the run records by `tools/site/make_figures.py`.

## Quick start

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU is the tested path; GPU checked once (see CHANGELOG)
pip install -e ".[dev]"

iron2field list                                   # registered tasks
iron2field rollout --policy scripted --num-envs 16   # writes runs/ExcavatorDig-v0_scripted_s0.json
iron2field bench --num-envs 1024 --steps 200      # environment throughput

# PPO or SAC with the study's settings (4,096 envs on the GPU, 100M steps):
iron2field train --algo ppo --seed 0              # checkpoint + runs/ExcavatorDig-v0_ppo_t0_s1000.json
iron2field evaluate --checkpoint runs/checkpoints/ExcavatorDig-v0_ppo_t0.pt
iron2field compare runs/*_s1000.json              # the protocol's verdict from records
```

```python
import iron2field
from iron2field.control import ScriptedDigger

env = iron2field.make("ExcavatorDig-v0", num_envs=64)
obs, info = env.reset(seed=0)
controller = ScriptedDigger(env.num_envs, env.cfg.machine, env.cfg.site)

for _ in range(env.max_steps):
    obs, reward, terminated, truncated, info = env.step(controller.act(obs))
    if "final_episode" in info:
        controller.reset_idx(info["final_index"])
        print(info["final_episode"]["delivered"])     # m^3 per finished episode
```

## Architecture

```mermaid
flowchart LR
    C["Controller<br/>act(obs)"] --> E["Vector env<br/>batching, auto-reset"]
    E --> T["Task<br/>scenarios, reward terms, observation"]
    E --> D["Dynamics<br/>pure step(state, command, params)"]
    D --> P["Physics primitives<br/>valves, arm, soil"]
    E --> R["Run records<br/>provenance, per-episode results"]
```

| Layer | Package | Status |
|---|---|---|
| Physics primitives: valve-controlled cylinders, arm kinematics and gravity, soil cutting and fill | [`physics`](src/iron2field/physics) | implemented |
| Machine model: design data, state, per-machine parameters, pure `Dynamics` contract, nominal excavator with a command delay line | [`machine`](src/iron2field/machine) | implemented |
| Task: scenarios, four named reward terms, observation layout | [`tasks`](src/iron2field/tasks) | implemented |
| Vector environment and task registry | [`envs`](src/iron2field/envs), [`registry`](src/iron2field/registry.py) | implemented |
| Controllers: scripted cycle on observations only | [`control`](src/iron2field/control) | implemented |
| Run records, safety gate and the `iron2field` command | [`records`](src/iron2field/records.py), [`evaluation`](src/iron2field/evaluation.py), [`cli`](src/iron2field/cli.py) | implemented |
| Learners: PPO and SAC on the batched environment, checkpoint, evaluation and run record | [`algos`](src/iron2field/algos) | implemented, no result yet |
| Sampling MPC, held-out plant, system identification, safety shield, Isaac Lab adapter | | planned |

The design of record, with every contract and the reasons behind it, is [docs/architecture.md](docs/architecture.md). Three decisions shape everything else:

- **Dynamics are pure functions of state.** Everything that evolves, including the command delay line, lives in `MachineState`. A planner can roll candidate commands forward from a copy, and system identification can replay a log through any model.
- **Controllers see observations, never simulator state.** The same interface serves a scripted cycle, a planner and a learned policy, and a planner plans with its own model, never with the plant it is scored on.
- **Reward is a set of named terms.** Productivity, safety, machine health and operator quality are reported separately, so a policy cannot hide a safety cost inside a productivity gain.

## The task: `ExcavatorDig-v0`

Dig in the trench, carry, dump into a truck bed at 90 degrees of swing, 60 s episodes at 20 Hz, with a person in the swing path in half the episodes. Four spool commands in, 26 observations out. Full specification: [docs/tasks/excavator_dig_v0.md](docs/tasks/excavator_dig_v0.md).

| Reward term | Measures |
|---|---|
| productivity | m^3 delivered into the truck |
| safety | steps inside the person's exclusion radius, truck-bed contact |
| machine health | load pressure above 90 % of relief, command jerk |
| operator quality | m^3 spilled |

`ExcavatorDig-v1` is the same task plus one potential-based `shaping` term that credits filling the bucket and carrying it toward the truck, without changing which policy is best ([protocol v1](docs/experiments/ppo_vs_sac_v1.md)). Dynamics, scenarios and the four terms above are identical, so delivery and safety compare across versions episode by episode.

`ExcavatorDig-v2` adds a machine-side guard that sits between any controller and the valves and brakes when the next command could carry the bucket tip into the person's exclusion zone, checked by looking ahead through the command delay and spool lag with the machine model. On 20,000 development episodes each, a random policy and the scripted cycle (which enters the zone in about 30 % of episodes unguarded) had no violation under the guard; the scripted cycle delivers 2.19 m^3 instead of 2.91 because the guard holds it where its path crosses the person.

## Method

- Pass and fail bars, seeds and the statistical test are committed before a study's first training run. First study: [PPO vs SAC v0](docs/experiments/ppo_vs_sac_v0.md) (pilot: neither learns), continued as [v1](docs/experiments/ppo_vs_sac_v1.md) on `ExcavatorDig-v1` (pilot: neither learns) and [v2](docs/experiments/ppo_vs_sac_v2.md) with a training-only start curriculum and squashed PPO (pilot: neither learns). [v3](docs/experiments/ppo_vs_sac_v3.md) adds action hold, phase-stratified curriculum starts and gate-filtered checkpoint selection, fixed after an exploratory phase on development seeds. [v4](docs/experiments/ppo_vs_sac_v4.md) runs the same recipe on `ExcavatorDig-v2`, learner plus machine-side guard, on fresh seeds. [v5](docs/experiments/ppo_vs_sac_v5.md) runs it on `ExcavatorDig-v3`, with the zone over the whole arm (issue 17): SAC plus guard beats the reference.
- Three training seeds before a recipe is called better; comparisons are paired on the same seeded scenarios.
- Every reported number comes from a JSON run record (`iron2field.run/1`) holding per-episode results, the git commit and dirty flag, the config hash, the machine model and a hash of its parameters, seeds and a board label. Host names are never recorded.
- Task ids are versioned. A change to dynamics, observations or reward is a new id; a refactor that keeps the id must reproduce its rollouts exactly.

## The four questions

Every result here will answer them from committed records.

1. **What ran, and on what.** Reference policies (zero, random, scripted; `reports/baselines/2026-12-10/`) and the PPO vs SAC pilots on `ExcavatorDig-v0` and `-v1`, twelve 100M-step GPU runs across three protocols that delivered nothing from the task's starts (`reports/pilot/2026-12-10/`).
2. **How the pipeline works.** [docs/architecture.md](docs/architecture.md) and the task specification.
3. **Issues found and their causes.** Every one is kept in [docs/ISSUES.md](docs/ISSUES.md).
4. **Each optimization with its measured before and after.** Pending.

## Development

```bash
ruff check src tests
mypy
pytest
```

CI runs lint, strict type checks, tests on Python 3.10 and 3.12 (CPU only) and a package build. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

See [CITATION.cff](CITATION.cff).

## License

Apache-2.0. Change log: [CHANGELOG.md](CHANGELOG.md).
