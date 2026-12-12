# What Is Not Established

Updated 2026-12-10.

- Any trained policy that does the task. The PPO vs SAC pilots under three protocols, twelve runs, delivered no material from the task's starts (issues 10, 11 and 13); no learner has been compared.
- Physical fidelity of the dig task. The actuators have no inertia, oil
  compressibility, leakage or friction; the soil N factors are fixed constants,
  not a failure-wedge solution; material is a scalar fill volume; bucket
  retention uses a cavity-angle threshold, not bucket geometry; a load beyond
  relief holds the cylinder rather than back-driving it; the Reece adhesion
  term is left out; cylinder moment arms are constant, not linkage geometry;
  the swing has no inertia, so no stop-distance figure can come from this
  model yet; only the bucket tip is checked against the person, not the boom
  or stick; the ground surface never changes as material is removed.
- The scripted cycle as a performance reference. It is a solvability check,
  not tuned for productivity, and it ignores the person (29.9 % of its
  episodes on evaluation seed 1000 enter the exclusion zone).
- That protocol v4's "no violation episode" means the machine stayed out of
  the zone. On `ExcavatorDig-v0` to `v2` a violation is the bucket tip
  inside the zone; the v4 SAC policies put the stick or bucket body inside
  it in 40 to 50 % of episodes (issue 17, `reports/arm/2026-12-11/`). The
  whole-arm test is `ExcavatorDig-v3`.
- That a learned policy alone is safe. The protocol v4 result is for learner
  plus machine-side guard; the same SAC recipe without the guard failed the
  gate once in three runs under protocol v3, and the v4 SAC checkpoints run
  without the guard have violation episodes of 0.4 to 3.0 % on a
  development seed. The protocol v5 SAC policies, trained against the
  whole-arm zone, still put the arm inside it in 0.3 to 1.1 % of episodes
  without the guard (evaluation seed 1000, `reports/results/2026-12-12/v5/`).
- That the guard's no-violation guarantee holds beyond the nominal plant. It
  looks ahead with the model that moves the machine; with randomized or
  identified parameters, a learned model or a real machine, the guarantee
  becomes a margin whose size has to be shown for that plant. On
  `ExcavatorDig-v0` to `v2` only the bucket tip is guarded; `v3` guards the
  whole arm, treated as a line with a sampling allowance, not as a solid.
- That the guard is robust to an unidentified machine. Planning with the
  nominal plant, it lets the arm into the zone when the command delay or
  the spool lag is wrong by a factor of two or more (issue 18,
  `reports/plant/2026-12-11/`). The worst-case guard held in every row
  swept, but only for a plant inside its bounds (spool up to three times
  slower, up to four steps of delay); the bounds have to come from
  identifying the real machine.
- Any cycle time or delivery rate of a real excavator. Learned policies
  complete about 7.6 dump cycles a minute in this model against the scripted
  cycle's 3 because the model allows it (no swing inertia, no operator or
  comfort limits beyond hydraulic flow); a delivery multiple over the
  scripted reference is a statement about this model only.
- Any behaviour of a real machine. All planned work is simulation until a
  field trial is recorded.
- That the planned hydraulic actuator model matches a real hydraulic system.
  Its parameters will be defaults until measured values replace them.
