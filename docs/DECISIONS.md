# Decision log

## 2026-12-10: a separate repository for heavy-equipment learning

Heavy-equipment work (hydraulic actuators, earthmoving tasks, sim-to-real for
large machines) gets its own repository instead of a task inside the robot-arm
repository, so each repository tells one story. Data center thermal and
cooling control is a different problem (process control, not robot learning)
and is out of scope here.

## 2026-12-10: contracts every learner shares

- **The time limit ends the return.** `ExcavatorDig-v0` scores delivery in a
  60 s shift, and the observation carries the elapsed fraction, so the time
  limit is part of the task. PPO and SAC both treat `truncated` as terminal
  and do not bootstrap past it. `info["final_obs"]` is still reported for
  diagnostics and for any later task whose limit is not part of the task.
- **Two random streams.** Scenarios come from one generator and plant noise
  from another, both set by `reset(seed)`, so adding noise to a machine model
  never changes which scenarios a seed produces. Scenarios are drawn on the
  CPU so evaluations pair across devices and boards.
- **Records are written outside the tracked tree.** `iron2field rollout`
  writes to the ignored `runs/` folder by default; records worth keeping are
  copied into `reports/` and committed. The dirty flag keeps counting
  untracked files, so an unadded source file still marks a run dirty.
- **A record names its plant.** Provenance holds the dynamics class and a hash
  and summary of `MachineParams`, because a held-out plant shares the task
  config with the nominal one. Records stay at schema `iron2field.run/1`:
  the new `machine` field is an addition, absent from records written
  before it.

