# iron2field

**A policy that scores well in simulation has not moved any dirt yet.** iron2field trains learned control for heavy equipment (excavators first) and asks of every result: how much of the score survives a plant the policy was not trained on, and why the rest was lost.

There is no real machine here. The stand-in is a held-out simulated plant with dynamics the training model cannot represent, so every transfer result in this repository is sim-to-sim and says so. It applies the method of [Bench2Field](https://github.com/obiedeh/bench2field), budgets written before the run and the gap measured rather than assumed, to learned control for large hydraulic machines.

An EmbodiedEdge project. Apache-2.0.

> **Status, 2026-12-10: scaffold only.** No task, policy or result exists yet. A section is added here when its first measured result lands. What is not established is listed in [NOT_CLAIMED.md](NOT_CLAIMED.md).

## Excavator dig-and-load task (implemented, not yet trained)

A batched simulation of a 20 t class backhoe excavator in plain PyTorch, so it runs on CPU while the GPU is busy, behind gymnasium's vector-environment interface (`reset(seed)`, `step(action)` returning observation, reward, terminated, truncated, info, with in-place auto-reset). An Isaac Lab backend would need a thin adapter for its dictionary observations.

- **Actuators** ([hydraulics.py](src/iron2field/physics/hydraulics.py)): boom, stick and bucket cylinders and the swing motor as valve-controlled actuators: orifice flow against load pressure, cap and rod areas, pump flow limit, stall at relief, command deadband and spool lag. Extension raises the boom, crowds the stick and curls the bucket, so digging works on the cap side as on a real backhoe.
- **Arm** ([kinematics.py](src/iron2field/physics/kinematics.py)): planar boom, stick and bucket on a swing axis, tip Jacobian, gravity loads from point masses and the payload.
- **Soil** ([soil.py](src/iron2field/physics/soil.py)): cutting resistance from the fundamental earthmoving equation with fixed N factors, bucket fill from area swept toward the cavity opening, hard ground outside the trench sector.
- **Task** ([excavator_dig.py](src/iron2field/envs/excavator_dig.py)): dig in the trench, carry, dump into a truck bed at 90 degrees of swing, 60 s episodes at 20 Hz, a person in the swing path in half the episodes. Four reward terms reported separately: productivity (m^3 delivered), safety (exclusion-zone steps and truck contact), machine health (pressure above 90 % of relief, command jerk), operator quality (m^3 spilled).
- **Scripted cycle** ([scripted.py](src/iron2field/control/scripted.py)): a state machine with proportional joint control. It is the solvability check in the test suite and the first classical reference. It ignores the person, so it is not a safety baseline.

No training run and no measured result yet.

## The four questions

Every result in this repository answers them, from committed records only.

1. **What ran, and on what.** Simulator, versions, policy and training recipe, board. Pending.
2. **How the pipeline works.** Task, observations, actions, reward terms, training and scoring. Pending.
3. **Issues found and their causes.** Every error is kept in [docs/ISSUES.md](docs/ISSUES.md), never cleaned up.
4. **Each optimization with its measured before and after.** Pending.

## Method

- Pass and fail bars are written before the run, never fitted to it.
- Three training seeds before a recipe is called better; comparisons are paired on the same seeded scenarios, with the test named.
- A simulation number is never reported as a field number. Where a sim-to-real gap is measured, both numbers and the gap are shown.
- Weights, checkpoints and videos stay out of git; records cite them by SHA-256 and size.

## Layout

```text
src/iron2field/   Package (empty until the first measured module)
tests/            Pytest suite, runs on a CPU-only machine
docs/             Decision log and issues log
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Change log

See [CHANGELOG.md](CHANGELOG.md).
