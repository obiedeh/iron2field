# Architecture

This document is the design of record. Code that disagrees with it is a bug in one or the other; fix whichever is wrong and note it in the change log.

## Problem

Learned control for heavy hydraulic machines has to answer one question before anything else: how much of what a policy scores in training survives on a machine it was not trained on, and why the rest is lost. That question shapes the system:

- the **machine model** must be swappable: a nominal model to train on, a held-out plant to test against, a fitted model from system identification, and later a GPU simulator, all behind one contract;
- the **task** (site layout, reward, what counts as success) must be independent of the machine model, so a result compares policies, not task definitions;
- **controllers** of every kind (scripted, sampling MPC, learned) must act through one interface, and a **safety layer** must sit between any controller and the machine;
- every number must come from a **run record** that can be traced to code, config, seeds and board.

## Layers

```mermaid
flowchart TB
    subgraph Controllers["Controllers: act(obs) only"]
        S[Scripted cycle]
        M["Sampling MPC (planned)"]
        L["Learned policies: PPO, SAC"]
    end
    SH["Safety shield: action filter (planned)"]
    subgraph Env["Environment"]
        E[VecEnv: batching, seeding, auto-reset, episode stats]
        T[Task: scenarios, reward terms, observation]
        D[Dynamics contract]
    end
    subgraph Models["Machine models: pure step functions"]
        N[Nominal model]
        H["Held-out plant (planned)"]
        F["Fitted model from system ID (planned)"]
    end
    I["Isaac Lab backend (planned): adapter at the environment interface"]
    R[Run records and evaluation]
    S & M & L --> SH --> E
    E --> T
    E --> D
    D -. implemented by .-> N & H & F
    M -. plans with its own model, never the plant .-> F
    I -. same vector-env interface .-> E
    E --> R
```

| Layer | Package | Status | Owns | Must not |
|---|---|---|---|---|
| Physics primitives | `iron2field.physics` | implemented | Valve and cylinder flow, arm kinematics and gravity, soil resistance and fill. Pure batched functions with analytic tests. | Know about tasks, rewards or episodes. |
| Machine model | `iron2field.machine` | implemented (nominal model) | `MachineSpec` (design data), `SiteGeometry`, `MachineState`, `MachineParams`, the `Dynamics` contract, `NominalExcavator`. | Compute rewards or decide episode ends. |
| Task | `iron2field.tasks` | implemented | Initial-state and scenario sampling, named reward terms, the observation and its layout (`OBS_LAYOUT`). | Integrate physics. |
| Environment | `iron2field.envs` | implemented | Batching, seeding, auto-reset, episode statistics, the vector-env interface. | Contain physics or reward logic. |
| Controllers | `iron2field.control`, `iron2field.policies` | scripted cycle implemented; MPC planned | Map observations to commands. | Read simulator state. |
| Learners | `iron2field.algos` | PPO and SAC implemented | Train against the vector-env interface, checkpoint the agent with its observation statistics, evaluate the mean action as a `Policy`. | Read simulator state, or evaluate on training or validation scenarios. |
| Safety | `iron2field.safety` | planned | Action filters between any controller and the machine, with every intervention logged. | Change the task's reward. |
| Evaluation | `iron2field.records`, `iron2field.rollout`, `iron2field.evaluation` | run records, rollouts and the safety gate implemented; paired comparisons planned | Run records with provenance; per-episode results; the safety gate. | Report a number not written to a record. |

Packages marked planned do not exist yet; they are created with their first tested implementation.

## Contracts

### Dynamics (`iron2field.machine.dynamics`)

```python
class Dynamics(Protocol):
    spec: MachineSpec
    site: SiteGeometry
    def step(self, state: MachineState, command: Tensor, params: MachineParams,
             dt: float, generator: Generator | None = None,
             ) -> tuple[MachineState, StepEvents]: ...
```

- **Pure.** The input state is never modified; everything that evolves is in the returned `MachineState`, including the command delay line (`command_queue`). A planner clones a state and rolls candidate commands forward; system identification replays a log through a model. Tested: `test_step_does_not_modify_its_input`.
- **Randomness is passed in.** A model with stochastic effects (for example latency jitter in the held-out plant) draws only from `generator`, so seeded runs repeat exactly.
- **Batched.** Every tensor has a leading batch dimension, used for parallel machines by the environment and for samples by a planner (`MachineState.repeat`, `MachineParams.repeat`). Tested: `test_repeated_batch_matches_single_rollouts`.
- **Parameters are data.** `MachineParams` holds per-machine supply pressure, valve deadband and time constant, soil density and cohesion, and command latency in steps. Randomization and system identification change data, never code.
- **Events, not rewards.** `StepEvents` reports material delivered and spilled, truck contact and tip position; the load pressure fraction is in the state.

Simulators that keep their own internal state, such as Isaac Lab, cannot meet this contract. They plug in one level up, at the environment interface, and a planner cannot roll them forward.

### Task (`iron2field.tasks.dig`)

- `sample_initial(n, generator, device) -> (MachineState, Scenario)`
- `reward(state, events, command, prev_command, scenario) -> (terms, violation)`, where `terms` is a dictionary of named reward terms
- `observe(state, scenario, time_fraction) -> Tensor`, laid out as `OBS_LAYOUT`

Training sums the terms; evaluation reports each one, so a policy cannot hide a safety cost inside a productivity gain.

### Controllers (`iron2field.policies.Policy`)

`act(obs) -> command` and `reset_idx(idx)`. A controller sees the observation and the machine's design data (`MachineSpec`), never `MachineState`. A planning controller (MPC) will receive a state estimate built from the observation and plan with its own model: the nominal or a fitted model, never the plant it is evaluated on. Otherwise a learned-versus-classical comparison would be against an oracle.

### Learners (`iron2field.algos`)

`ppo.train` and `sac.train` take an environment, a frozen settings dataclass (defaults are the study's), a step budget and a seed, and return an agent: an `nn.Module` with a `RunningNorm` and `mean_action(obs)`. Both treat `terminated | truncated` as the end of the return; SAC stores `info["final_obs"]` as the next observation of a finished row. Training calls `stagger_episodes` once after reset so episodes do not all end on the same step; evaluation never does. `curriculum.StartCurriculum` is a training-only reset hook (`env.reset_hook`) that starts a share of episodes from a bank of scripted-cycle states, copying states and never commands. `runner.train_and_evaluate` adds the validation curve, the checkpoint (`iron2field.checkpoint/1`, with settings and observation statistics) and the run record, whose `training` block holds the settings, their SHA-256, the checkpoint's SHA-256 and the curve. Evaluation wraps the agent in `DeterministicPolicy` and goes through `run_episodes`, so learned and reference policies are scored by the same code on the same scenarios.

### Environment (`iron2field.envs`)

Gymnasium's vector convention: `reset(seed) -> (obs, info)`, `step(action) -> (obs, reward, terminated, truncated, info)`, tensors shaped `(num_envs, ...)`, finished environments reset in place and reported in `info["final_episode"]`, with their last observation in `info["final_obs"]` (rows aligned with `info["final_index"]`; gymnasium 1.x uses full-batch arrays with a mask instead). Learners treat the time limit as terminal. `reset(seed)` seeds two streams: scenarios, drawn on the CPU so a seed means the same scenarios on every device, and plant noise, passed to `Dynamics.step` as its `generator`. Isaac Lab's direct workflow returns the same tuple with dictionary observations (`VecEnvObs`), so its backend is an adapter at this interface.

### Versioning

Task ids carry a version (`ExcavatorDig-v0`). Any change to dynamics, observation layout or reward registers a new version: `ExcavatorDig-v1` adds a potential-based shaping term through its own config type, `DigEnvConfigV1`, so v0's config and hash do not change. `ExcavatorDig-v2` (`DigEnvConfigV2`) is v1 with a machine-side exclusion guard (`iron2field.safety.guard`): every command, from any controller, passes through it before the machine. It accepts a command only if one step of it followed by braking through the delay line and the spool lag keeps the bucket tip a margin outside the person's exclusion zone, using the same model that moves the machine, and brakes otherwise; by induction the tip never enters the zone from a start outside it. v2 also redraws a person placed within 1 m of the start pose, because a violation at the first step cannot be avoided. Episode results count the steps the guard braked (`guard_steps`, zero in unguarded versions). `ExcavatorDig-v3` (`DigEnvConfigV3`) applies the zone to every point of the boom, stick and bucket (`iron2field.safety.clearance`, sampled along each link with the sampling error added to the guard margin) in the guard, the start redraw, the start-bank filter and the reward's violation; every version records `arm_violation_steps`. A run record names the task id, the hash of the full config, the dynamics class and a hash of every machine's `MachineParams`, so two records that agree on all four ran the same problem. A committed fixture (`tests/data/regression_v0.json`) checks `-v0` rollouts within float tolerance on every CI run. Refactors that keep a version must reproduce its rollouts exactly; the machine and task split of 2026-12-10 was checked this way against a saved rollout (random and scripted policies, seeded, across auto-resets): observations and rewards bit-identical.

## Key decisions

1. **Plain PyTorch first, Isaac Lab second.** The machine model is a few hundred lines of batched tensor math that runs on CPU or GPU. That keeps tests fast and lets work proceed while the GPU serves other studies. Isaac Lab joins as a second environment backend, behind the same vector-env interface, when contact-rich soil matters.
2. **Quasi-static hydraulics.** Cylinder speed follows valve flow at once; no oil compressibility or actuator inertia in the nominal model. This is a simplification, not an established result for this machine class: the held-out plant adds what the nominal model omits (friction, leakage, latency jitter), so the size of the transfer gap measures what the simplification costs.
3. **Shield as an action filter (planned).** The shield sees the observation and the proposed command and returns a safe command plus an intervention flag. It works the same in front of a scripted cycle, MPC or a learned policy, and its intervention rate is a reported metric.
4. **Records before claims.** Every reported number is read from a JSON run record carrying the git commit, dirty flag, config hash, seeds and board label. Host names are never recorded.
5. **Pre-registered comparisons.** Pass and fail bars, seeds and the statistical test for a study are committed before its first training run.

## What is deliberately out of scope

Real-machine control, particle or continuum soil, multi-machine coordination and perception. Each would be a new layer behind the same contracts, not a change to them.
