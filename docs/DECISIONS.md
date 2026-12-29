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

## 2026-12-10: training spreads episode phase; evaluation does not

Every `ExcavatorDig-v0` episode lasts exactly 1,200 steps, so after one reset
all 4,096 training episodes would end on the same step forever, and each
24-step PPO batch would see one slice of the shift while SAC's replay mixes
them all. That would handicap PPO for a harness reason, not an algorithmic
one. Training therefore sets each environment's step count to a random point
of the episode once after reset (`stagger_episodes`); only the first episode
of each environment is shortened. Evaluation and validation start every
episode at step 0, so their scenarios stay paired with the reference
records. The protocol lists this under its fixed settings.

## 2026-12-10: shape the dig reward in a new task version, not inside v0

After the v0 pilot (issue 10) the owner chose a shaped task over
demonstrations or accepting the null. Demonstrations from the scripted cycle
were rejected because that cycle ignores the person and would teach the
behaviour the safety gate rejects. The shaping is potential-based, so the
optimal policy of the task reward is unchanged, and it lives in
`ExcavatorDig-v1` with its own config type: `DigEnvConfig` and the v0 config
hash are untouched, so v0 records keep pairing with new ones. The jerk and
pressure penalties, which also tax exploration, are left as they are:
changing them would change the objective, not only the signal.

## 2026-12-10: protocol v2, a training-only start curriculum and squashed PPO

After the v1 pilot the owner approved two changes. Training episodes start
from scripted-cycle states half of the time, so delivery is reachable early
and the learners can work back toward digging; only states are copied, never
commands, and evaluation never uses it, so results stay paired with every
earlier record. PPO now squashes its actions with tanh like SAC, because the
clamp had removed its exploration (issue 12). The reset hook that carries the
curriculum is an attribute of the environment, not part of its config, so
the v0 and v1 config hashes are unchanged.


## 2026-12-11: protocol v3, action hold, phase-stratified starts and gate-filtered selection

The owner asked for the study to be carried to a result. An exploratory phase
on development seeds (200 to 202, validation 2500, evaluation 2600) found what
the v2 pilot lacked: deciding every 5 control steps, and drawing curriculum
starts evenly over the scripted cycle's phases, let both learners deliver from
the task's own starts. Protocol v3 fixes that recipe, a 400 million step
budget, and checkpoint selection on the validation seed with a 0.5 % margin
under the gate's violation limit, before any run under it. Two rules change
with stated reasons: one algorithm failing the pilot no longer stops the
protocol (PPO is known to fail on some seeds, issue 14), and the comparable-
delivery verdict asks each run, not the mean, to reach 90 % of the reference.
SAC's update rate was chosen on development curves and PPO's settings were
not tuned, so the result compares these recipes, not the algorithms in
general.

## 2026-12-11: protocol v4, learner plus a machine-side guard

Protocol v3's one gate failure came from a reward that pays more for a last
bucket than it charges for a few steps inside the exclusion zone, and from
start poses already inside it. Reweighting the reward is the owner's call and
would leave safety a statistical property of a learned policy. A guard
between every controller and the valves, which looks ahead through the delay
line and spool lag with the machine model and brakes when the tip would come
within a margin of the zone, makes the exclusion hold by construction for the
nominal plant. Protocol v4 states the claim as learner plus guard, keeps the
2.907 m^3 bar, uses seeds never used before and adds the guarded scripted
cycle as a second reference.

## 2026-12-28: which episodes the 3D page shows

For each controller on the page, three episodes come from one recording of 64
environments on development seed 2600:

- **Typical:** delivered volume closest to the median of the 64.
- **Worst:** least delivered volume. A failed episode is shown, not left out.
- **Shown:** the one used publicly, environment 15 for both controllers.

A tie goes to the lowest environment number. The exporter picks the first two
from the recording, so nobody chooses them by eye. The rule was written after
the episode totals were known and before the typical and worst episodes were
viewed. The full recording keeps all 64 episodes outside git.
