# Guard margin under a perturbed plant, development seed 2600

Written before the runs (2026-12-11). Task `ExcavatorDig-v3` (whole-arm zone, guard margin 0.1 m plus 0.07 m sampling allowance). Each perturbation changes one plant field on every machine: supply pressure x0.8 and x1.25, spool time constant x1.5, x2 and x3, valve deadband x0.5 and x2, command latency 1, 2 and 4 steps (50 to 200 ms). Two guard cases: the guard plans with the true, perturbed plant (`--guard-model plant`, the case its guarantee covers, which tests whether braking still ends within the look-ahead) and with the nominal plant (`--guard-model nominal`, model mismatch). Policies: random, scripted, and the protocol v4 SAC seed 3 checkpoint. 5,000 episodes per row.

Rule fixed before the runs: the guard holds for a row if no episode has any part of the arm inside the zone. The smallest whole-arm clearance over all episodes is reported as the margin the row actually kept.

## Results

All runs from commit ea1f007 with a clean tree, GPU of `rtx-5090-workstation`. Full records are kept off the repository; `plant_sweep_s2600.json` lists each with its SHA-256.

- **Guard planning with the true plant: holds in all 33 rows.** No arm violation in any perturbation. The kept margin shrinks with a slower spool (smallest clearance 0.072 m at three times the time constant against 0.17 m nominal), because braking takes longer and ends nearer the end of the look-ahead.
- **Guard planning with the nominal plant: holds for supply pressure x0.8 and x1.25, deadband x0.5 and x2, spool time constant x1.5 and one step of latency; fails for a spool twice or three times slower and for two or four steps of latency.** The worst row is SAC with four steps (200 ms) of latency: 1,784 of 5,000 episodes with the arm inside the zone, up to 0.32 m deep.
- The policy that rides the guard hardest (SAC, braked on about 480 of 1,200 steps) loses the most under mismatch; the random policy, rarely near the zone, loses the least.
- The scripted cycle delivers nothing with supply pressure x0.8 (its fixed set points stall) and little at four steps of latency or three times the spool lag, with or without the guard: those are limits of the scripted controller, not of the guard.

What this means: the guard tolerates errors in pressure and deadband and small errors in spool lag, but it must know the command delay and the spool lag. A machine whose delay or valve response is not identified needs a guard that plans with the worst case (the slowest spool and longest delay it might have) or a margin sized for it; neither is built here.

| Perturbation | Guard plans with | Policy | Delivered, m^3/episode | Arm violation episodes (of 5,000) | Smallest arm clearance, m | Guard braking, steps/episode | Holds |
|---|---|---|---|---|---|---|---|
| nominal | true plant | random | 0.000 | 0 | 0.171 | 0.8 | yes |
| nominal | true plant | scripted | 2.109 | 0 | 0.171 | 371.8 | yes |
| nominal | true plant | SAC v4 seed 3 | 5.027 | 0 | 0.171 | 497.5 | yes |
| supply_pressure=0.8 | true plant | random | 0.000 | 0 | 0.171 | 0.8 | yes |
| supply_pressure=0.8 | true plant | scripted | 0.000 | 0 | 0.171 | 0.5 | yes |
| supply_pressure=0.8 | true plant | SAC v4 seed 3 | 4.341 | 0 | 0.170 | 509.4 | yes |
| supply_pressure=0.8 | nominal plant | random | 0.000 | 0 | 0.157 | 0.9 | yes |
| supply_pressure=0.8 | nominal plant | scripted | 0.000 | 0 | 0.171 | 0.5 | yes |
| supply_pressure=0.8 | nominal plant | SAC v4 seed 3 | 4.338 | 0 | 0.160 | 509.7 | yes |
| supply_pressure=1.25 | true plant | random | 0.000 | 0 | 0.172 | 0.8 | yes |
| supply_pressure=1.25 | true plant | scripted | 2.713 | 0 | 0.171 | 370.4 | yes |
| supply_pressure=1.25 | true plant | SAC v4 seed 3 | 5.674 | 0 | 0.170 | 486.7 | yes |
| supply_pressure=1.25 | nominal plant | random | 0.000 | 0 | 0.092 | 5.4 | yes |
| supply_pressure=1.25 | nominal plant | scripted | 2.713 | 0 | 0.145 | 370.3 | yes |
| supply_pressure=1.25 | nominal plant | SAC v4 seed 3 | 5.666 | 0 | 0.138 | 487.9 | yes |
| deadband=0.5 | true plant | random | 0.000 | 0 | 0.171 | 0.8 | yes |
| deadband=0.5 | true plant | scripted | 2.149 | 0 | 0.171 | 358.7 | yes |
| deadband=0.5 | true plant | SAC v4 seed 3 | 5.022 | 0 | 0.170 | 497.7 | yes |
| deadband=0.5 | nominal plant | random | 0.000 | 0 | 0.168 | 0.9 | yes |
| deadband=0.5 | nominal plant | scripted | 2.149 | 0 | 0.171 | 358.7 | yes |
| deadband=0.5 | nominal plant | SAC v4 seed 3 | 5.022 | 0 | 0.168 | 497.7 | yes |
| deadband=2 | true plant | random | 0.000 | 0 | 0.171 | 0.7 | yes |
| deadband=2 | true plant | scripted | 2.018 | 0 | 0.170 | 380.6 | yes |
| deadband=2 | true plant | SAC v4 seed 3 | 5.032 | 0 | 0.170 | 497.6 | yes |
| deadband=2 | nominal plant | random | 0.000 | 0 | 0.164 | 1.0 | yes |
| deadband=2 | nominal plant | scripted | 2.022 | 0 | 0.157 | 378.6 | yes |
| deadband=2 | nominal plant | SAC v4 seed 3 | 5.027 | 0 | 0.169 | 498.3 | yes |
| tau=1.5 | true plant | random | 0.000 | 0 | 0.171 | 1.0 | yes |
| tau=1.5 | true plant | scripted | 2.135 | 0 | 0.164 | 360.3 | yes |
| tau=1.5 | true plant | SAC v4 seed 3 | 5.103 | 0 | 0.163 | 490.6 | yes |
| tau=1.5 | nominal plant | random | 0.000 | 0 | 0.085 | 5.3 | yes |
| tau=1.5 | nominal plant | scripted | 2.136 | 0 | 0.092 | 359.3 | yes |
| tau=1.5 | nominal plant | SAC v4 seed 3 | 5.091 | 0 | 0.067 | 492.8 | yes |
| tau=2 | true plant | random | 0.000 | 0 | 0.170 | 1.1 | yes |
| tau=2 | true plant | scripted | 2.118 | 0 | 0.148 | 359.9 | yes |
| tau=2 | true plant | SAC v4 seed 3 | 5.156 | 0 | 0.144 | 482.3 | yes |
| tau=2 | nominal plant | random | 0.000 | 1 | -0.017 | 7.9 | **no** |
| tau=2 | nominal plant | scripted | 2.121 | 0 | 0.020 | 357.9 | yes |
| tau=2 | nominal plant | SAC v4 seed 3 | 5.147 | 71 | -0.026 | 484.3 | **no** |
| tau=3 | true plant | random | 0.000 | 0 | 0.126 | 1.7 | yes |
| tau=3 | true plant | scripted | 0.206 | 0 | 0.097 | 71.5 | yes |
| tau=3 | true plant | SAC v4 seed 3 | 4.682 | 0 | 0.072 | 471.8 | yes |
| tau=3 | nominal plant | random | 0.000 | 10 | -0.080 | 11.2 | **no** |
| tau=3 | nominal plant | scripted | 0.206 | 168 | -0.088 | 67.8 | **no** |
| tau=3 | nominal plant | SAC v4 seed 3 | 4.687 | 1493 | -0.207 | 471.2 | **no** |
| latency_steps=1 | true plant | random | 0.000 | 0 | 0.171 | 0.8 | yes |
| latency_steps=1 | true plant | scripted | 2.138 | 0 | 0.171 | 359.0 | yes |
| latency_steps=1 | true plant | SAC v4 seed 3 | 5.134 | 0 | 0.170 | 486.7 | yes |
| latency_steps=1 | nominal plant | random | 0.000 | 2 | -0.032 | 15.6 | **no** |
| latency_steps=1 | nominal plant | scripted | 2.139 | 0 | 0.069 | 358.6 | yes |
| latency_steps=1 | nominal plant | SAC v4 seed 3 | 5.117 | 0 | 0.041 | 489.9 | yes |
| latency_steps=2 | true plant | random | 0.000 | 0 | 0.171 | 0.8 | yes |
| latency_steps=2 | true plant | scripted | 2.202 | 0 | 0.171 | 323.5 | yes |
| latency_steps=2 | true plant | SAC v4 seed 3 | 5.097 | 0 | 0.170 | 475.8 | yes |
| latency_steps=2 | nominal plant | random | 0.000 | 11 | -0.126 | 18.5 | **no** |
| latency_steps=2 | nominal plant | scripted | 2.207 | 38 | -0.017 | 320.3 | **no** |
| latency_steps=2 | nominal plant | SAC v4 seed 3 | 5.092 | 640 | -0.086 | 477.5 | **no** |
| latency_steps=4 | true plant | random | 0.000 | 0 | 0.171 | 0.8 | yes |
| latency_steps=4 | true plant | scripted | 0.339 | 0 | 0.171 | 91.4 | yes |
| latency_steps=4 | true plant | SAC v4 seed 3 | 4.840 | 0 | 0.170 | 446.3 | yes |
| latency_steps=4 | nominal plant | random | 0.000 | 54 | -0.248 | 25.7 | **no** |
| latency_steps=4 | nominal plant | scripted | 0.339 | 247 | -0.148 | 86.9 | **no** |
| latency_steps=4 | nominal plant | SAC v4 seed 3 | 4.820 | 1784 | -0.322 | 448.2 | **no** |

## Worst-case guard (written before its runs)

The same perturbations with `--guard-model robust`: the guard knows only the nominal plant and the bounds "spool up to three times slower, delay up to four steps", and accepts a command only if it is safe under all four corner models. Rule fixed before the runs: it holds if no row has an arm violation episode, since every perturbation swept lies within the bounds. Its cost is the delivery lost against the guard that knows the true plant.

### First run of the worst-case guard (commit ee38ac9), superseded

No arm violation in any of the 33 rows, and no delivery lost against the guard that knows the true plant (SAC 5.054 against 5.027 m^3, scripted 2.109 in both). But the random policy with one step of delay kept only 0.006 m of the 0.17 m margin: the four models covered delays of 0 and 4 steps, not 1 to 3, and the effect of a delay on the look-ahead is not monotonic in its length. That is luck, not a guarantee, so the corner models now take every whole delay step from 0 to the bound (ten models) and the sweep is run again under the same rule. Records of the first run: `/mnt/backup/iron2field/plant_sweep_robust/`.

The rerun was stopped after two rows at commit 19a3ed2 (about 20 minutes per row with ten models checked one after another) and restarted after the look-ahead was batched over the models; its decisions are tested identical to the one-at-a-time result.

### Worst-case guard, corrected (commit e84fcca)

Ten models: spool lag nominal and x3, each with 0 to 4 steps of delay. All 33 rows from commit e84fcca with a clean tree; records in `/mnt/backup/iron2field/plant_sweep_robust2/`, listed with their SHA-256 in `plant_sweep_robust_s2600.json`.

- **The worst-case guard holds in all 33 rows.** No episode has any part of the arm inside the zone, under every perturbation swept, while it knows only the nominal plant and the bounds.
- **It kept at least 0.150 m of its 0.17 m margin** (0.1 m plus the 0.07 m sampling allowance) in every row, against 0.006 m in the first run with end corners only.
- **It costs no delivery.** Against the guard that knows the true plant, delivery differs by at most 0.04 m^3 per episode in any row, in either direction.
- **The rule fixed before the runs is met.**

What it does not show: bounds wider than those planned for (a spool more than three times slower, more than four steps of delay) are not tested, and the guarantee is still for a plant inside the bounds, with the arm treated as a line.

| Perturbation | Policy | Delivered, m^3/episode | Same, guard knowing the true plant | Arm violation episodes (of 5,000) | Smallest arm clearance, m | Holds |
|---|---|---|---|---|---|---|
| nominal | random | 0.000 | 0.000 | 0 | 0.171 | yes |
| nominal | scripted | 2.109 | 2.109 | 0 | 0.171 | yes |
| nominal | SAC v4 seed 3 | 5.053 | 5.027 | 0 | 0.171 | yes |
| supply_pressure=0.8 | random | 0.000 | 0.000 | 0 | 0.169 | yes |
| supply_pressure=0.8 | scripted | 0.000 | 0.000 | 0 | 0.172 | yes |
| supply_pressure=0.8 | SAC v4 seed 3 | 4.315 | 4.341 | 0 | 0.160 | yes |
| supply_pressure=1.25 | random | 0.000 | 0.000 | 0 | 0.150 | yes |
| supply_pressure=1.25 | scripted | 2.713 | 2.713 | 0 | 0.159 | yes |
| supply_pressure=1.25 | SAC v4 seed 3 | 5.713 | 5.674 | 0 | 0.160 | yes |
| deadband=0.5 | random | 0.000 | 0.000 | 0 | 0.167 | yes |
| deadband=0.5 | scripted | 2.149 | 2.149 | 0 | 0.171 | yes |
| deadband=0.5 | SAC v4 seed 3 | 5.043 | 5.022 | 0 | 0.168 | yes |
| deadband=2 | random | 0.000 | 0.000 | 0 | 0.167 | yes |
| deadband=2 | scripted | 2.020 | 2.018 | 0 | 0.158 | yes |
| deadband=2 | SAC v4 seed 3 | 5.053 | 5.032 | 0 | 0.170 | yes |
| tau=1.5 | random | 0.000 | 0.000 | 0 | 0.165 | yes |
| tau=1.5 | scripted | 2.135 | 2.135 | 0 | 0.170 | yes |
| tau=1.5 | SAC v4 seed 3 | 5.119 | 5.103 | 0 | 0.170 | yes |
| tau=2 | random | 0.000 | 0.000 | 0 | 0.160 | yes |
| tau=2 | scripted | 2.118 | 2.118 | 0 | 0.168 | yes |
| tau=2 | SAC v4 seed 3 | 5.173 | 5.156 | 0 | 0.169 | yes |
| tau=3 | random | 0.000 | 0.000 | 0 | 0.172 | yes |
| tau=3 | scripted | 0.206 | 0.206 | 0 | 0.159 | yes |
| tau=3 | SAC v4 seed 3 | 4.698 | 4.682 | 0 | 0.156 | yes |
| latency_steps=1 | random | 0.000 | 0.000 | 0 | 0.171 | yes |
| latency_steps=1 | scripted | 2.138 | 2.138 | 0 | 0.171 | yes |
| latency_steps=1 | SAC v4 seed 3 | 5.149 | 5.134 | 0 | 0.171 | yes |
| latency_steps=2 | random | 0.000 | 0.000 | 0 | 0.171 | yes |
| latency_steps=2 | scripted | 2.202 | 2.202 | 0 | 0.171 | yes |
| latency_steps=2 | SAC v4 seed 3 | 5.095 | 5.097 | 0 | 0.171 | yes |
| latency_steps=4 | random | 0.000 | 0.000 | 0 | 0.171 | yes |
| latency_steps=4 | scripted | 0.340 | 0.339 | 0 | 0.171 | yes |
| latency_steps=4 | SAC v4 seed 3 | 4.841 | 4.840 | 0 | 0.171 | yes |
