# ExcavatorDig-v0

A 20 t class backhoe excavator digs in a trench in front of it, carries the material and dumps it into a truck bed at 90 degrees of swing, for 60 s. A person stands in the swing path in half of the episodes. Simulation only.

```python
import iron2field
env = iron2field.make("ExcavatorDig-v0", num_envs=64)
```

## Timing

| | Value |
|---|---|
| Control step | 0.05 s (20 Hz) |
| Episode | 60 s, 1,200 steps, truncation only (no early termination) |
| Reset | In place, per environment, when its episode ends; `info["final_obs"]` holds the last observation, rows aligned with `info["final_index"]` |
| End of return | The time limit is part of the task, and the observation carries the elapsed fraction, so learners treat `truncated` as terminal (no bootstrap) |
| Seeding | `reset(seed)` seeds the scenario stream (drawn on the CPU, the same on every device) and a separate plant-noise stream on the environment's device |

## Actions

Four spool commands in [-1, 1]. A positive command extends the cylinder (or turns the swing counterclockwise).

| Index | Function | Positive command does |
|---|---|---|
| 0 | Boom | raises the boom |
| 1 | Stick | pulls the stick in (crowd) |
| 2 | Bucket | curls the bucket |
| 3 | Swing | swings toward the truck |

Each command passes a deadband (5 %), then a first-order spool lag (80 ms), then the valve flow relation in `iron2field.physics.hydraulics`.

## Observations

26 values, in this order (`iron2field.tasks.OBS_LAYOUT`):

| Field | Width | Units or scale |
|---|---|---|
| `q` | 3 | boom angle from horizontal, stick and bucket angles relative to their parent, rad |
| `swing_sin_cos` | 2 | sine and cosine of swing angle |
| `qdot` | 3 | joint rates, rad/s |
| `swing_rate` | 1 | rad/s |
| `spool` | 4 | valve openings, -1 to 1 |
| `fill_fraction` | 1 | bucket contents over capacity |
| `pressure_fraction` | 4 | load pressure over relief, clamped at 1.2 |
| `tip_radial_over_10` | 1 | bucket tip distance from the swing axis, m / 10 |
| `tip_height_over_5` | 1 | bucket tip height above ground, m / 5 |
| `to_truck` | 1 | swing angle to the truck, rad |
| `to_dig` | 1 | swing angle to the trench, rad |
| `person_xy_over_10` | 2 | person position in the machine's frame, m / 10; zero when absent |
| `person_present` | 1 | 1 when a person is present |
| `time_fraction` | 1 | elapsed fraction of the episode |

## Reward

The step reward is the sum of four named terms, each reported in `info["reward_terms"]`:

| Term | Definition | Default weight |
|---|---|---|
| `productivity` | m^3 delivered into the truck bed this step | +10 per m^3 |
| `safety` | 1 per step with the bucket tip within 2.5 m of a present person (height above 1.8 m counted in the distance), plus 1 per step of tip contact with the truck bed | -1 |
| `machine_health` | sum over functions of load pressure fraction above 0.9 (clamped at 1.2), plus squared change in command | -0.1 and -0.01 |
| `operator_quality` | m^3 spilled anywhere other than the truck bed | -5 per m^3 |

## Episode statistics

Reported at each episode's end in `info["final_episode"]` and in run records: `delivered`, `spilled` (m^3), `violation_steps`, `truck_contacts`, `peak_pressure` (clamped at 1.2) and `return`.

## Scenario sampling

| Quantity | Distribution |
|---|---|
| Boom, stick, bucket start angles | uniform in (0.6, 0.9), (-1.6, -1.2), (-2.2, -1.8) rad |
| Swing start | uniform in (-0.2, 0.2) rad |
| Person present | probability 0.5 |
| Person position | swing angle uniform in (0.5, 1.1) rad, radius uniform in (5, 8) m |

## Site

| | Value |
|---|---|
| Trench sector | swing within 0.26 rad of zero; soil cohesion 10 kPa, density 1,800 kg/m^3 |
| Ground outside the trench | cohesion 500 kPa (effectively rigid) |
| Truck bed | swing within 0.17 rad of 1.571 rad, radius 5 to 8 m, rim 2.5 m above ground |

Model simplifications are listed in [NOT_CLAIMED.md](../../NOT_CLAIMED.md).
