# Guard margin under a perturbed plant, development seed 2600

Written before the runs (2026-12-11). Task `ExcavatorDig-v3` (whole-arm zone, guard margin 0.1 m plus 0.07 m sampling allowance). Each perturbation changes one plant field on every machine: supply pressure x0.8 and x1.25, spool time constant x1.5, x2 and x3, valve deadband x0.5 and x2, command latency 1, 2 and 4 steps (50 to 200 ms). Two guard cases: the guard plans with the true, perturbed plant (`--guard-model plant`, the case its guarantee covers, which tests whether braking still ends within the look-ahead) and with the nominal plant (`--guard-model nominal`, model mismatch). Policies: random, scripted, and the protocol v4 SAC seed 3 checkpoint. 5,000 episodes per row.

Rule fixed before the runs: the guard holds for a row if no episode has any part of the arm inside the zone. The smallest whole-arm clearance over all episodes is reported as the margin the row actually kept.
