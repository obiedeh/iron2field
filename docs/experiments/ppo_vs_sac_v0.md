# Protocol: PPO vs SAC on ExcavatorDig-v0

Status: approved 2026-12-10 with the declared pilot (option 2 below). The pilot ran the same day and neither algorithm met its bar, so seeds 0 to 2 have not run and the settings below are unchanged; the owner chose to continue on a shaped task version under [protocol v1](ppo_vs_sac_v1.md). A later change is a new version of this file with its reason, and runs made under an older version are reported under that version.

## Question

At the same number of environment steps, does PPO or SAC learn a dig-and-load policy that delivers more material than the scripted reference without trading safety for it?

## Reference numbers (measured before any training)

Commit fd30022, `rtx-5090-workstation`, CPU, evaluation seed 1000, 1,000 scenarios, one 60 s episode each. Records: `reports/baselines/2026-12-10/`.

| Policy | Delivered, m^3 per episode (mean, sd) | Episodes with an exclusion-zone violation | Truck contacts per episode | Spilled, m^3 per episode |
|---|---|---|---|---|
| zero | 0.000 | 0.3 % | 0.00 | 0.000 |
| random | 0.000 | 4.2 % | 0.00 | 0.003 |
| scripted | 2.907 (0.226) | 29.9 % | 0.00 | 0.075 |

The zero policy's 0.3 % are three scenarios where the person stands inside the zone around the resting bucket from the first step; a policy could avoid them only by moving away. The scripted cycle ignores the person and delivers under 1 m^3 in 0.6 % of scenarios (issues 8 and 9). The same scripted evaluation on the GPU (`ExcavatorDig-v0_scripted_s1000_cuda.json`, commit f05c41a) matches the CPU record episode by episode within the records' rounding of 1e-6.

Throughput on the same board, from `iron2field bench` output (not a run record): about 2.4 million env-steps/s at 4,096 environments on the GPU, environment only, random actions.

## Pilot (declared before it ran)

The random policy delivers nothing in 1,000 episodes and productivity is paid only when material lands in the truck, so both algorithms may fail to learn within the budget. The protocol was approved with a pilot first:

- **Runs.** Both algorithms, settings as written below, training seeds 100 and 101: four runs. Each uses the full budget of 100 million environment steps, because a GPU check measured about 3 minutes per PPO run and 7 per SAC run, and a shorter pilot could miss learning that starts late.
- **What it reads.** Only the validation curve (seed 2000, 200 scenarios). The pilot never evaluates on seed 1000 (`iron2field train --eval-envs 0`), and no pilot number is reported as a result.
- **What "learns" means.** Mean validation delivery at the end of the run of at least 0.29 m^3 per episode (10 % of the scripted reference) on both pilot seeds.
- **Outcome.** If both algorithms learn, the settings below freeze unchanged and seeds 0 to 2 run. If either does not, the pilot stops and is reported to the owner with its curves. Any change of settings is then the owner's decision, gets the same budget of trials for both algorithms, may touch only learning rate, PPO steps per environment and entropy weight, SAC updates per vector step, random-action steps and initial entropy weight, and is written here before seeds 0 to 2 run.

Reward shaping is out of scope either way: a change to the reward is a new task id.

## Pilot outcome (2026-12-10)

Commit 3729c79, clean, GPU of `rtx-5090-workstation`. Records: `reports/pilot/2026-12-10/`; checkpoints under `/mnt/backup/iron2field/pilot/`, named in each record with their SHA-256.

| Run | Steps | Training wall time | Validation delivery, every 10M steps | Validation return at the end |
|---|---|---|---|---|
| PPO, seed 100 | 100.1M | 114 s | 0.000 at all ten points | -0.050 |
| PPO, seed 101 | 100.1M | 117 s | 0.000 at all ten points | -0.036 |
| SAC, seed 100 | 100.0M | 263 s | 0.000 at all ten points | -0.064 |
| SAC, seed 101 | 100.0M | 263 s | 0.000 at all ten points | -0.059 |

No training episode delivered material either (`train_delivered` 0.000 in every logged interval). Neither algorithm learns by the pilot's definition, so the protocol stops here. Both learners improve on a small dense-reward task through the same code (`tests/test_learners_learn.py`), so the zero is a property of this task's reward with these settings, not a learner that cannot learn. Both converge to returns near zero: they avoid every penalty by not completing a dig. Issue 10.

## Fixed before any run

- **Task and plant.** `ExcavatorDig-v0`, nominal machine model, nominal parameters, no randomization. A run whose record names another dynamics class or parameter hash is not part of this comparison.
- **Budget.** 100 million environment steps per run, 4,096 environments, on the GPU of `rtx-5090-workstation`. Wall time is reported and does not decide anything.
- **Seeds.** Training seeds 0, 1 and 2, each setting the environment and network initialization. Evaluation seed 1000 (the scenarios above) is never used in training. Learning curves are logged on validation seed 2000 (200 scenarios) and decide nothing.
- **Checkpoint.** The final checkpoint of each run is evaluated, with the mean action. No checkpoint is chosen by its evaluation score.
- **End of return.** The time limit is terminal for both algorithms (`docs/DECISIONS.md`).
- **Shared settings.** Observations normalized by a running mean and variance (kept in the checkpoint, frozen at evaluation); actor and critics are MLPs with two hidden layers of 256 units and ELU; discount 0.995; reward as defined by the task, unscaled.
- **Episode phase.** After the first reset, each training environment's step count is set to a random point of the 60 s episode (`ExcavatorDigEnv.stagger_episodes`), so resets spread out instead of all 4,096 episodes ending on the same step; otherwise each PPO batch would cover one slice of the shift while SAC's replay mixes them. Evaluation and validation start every episode at step 0.
- **PPO.** 24 steps per environment per update, 4 epochs, 4 minibatches, learning rate 3e-4 (Adam), clip 0.2, GAE lambda 0.95, value loss weight 1.0, entropy weight 0.0, gradient norm clip 1.0, state-independent log standard deviation starting at 0.0, Adam epsilon 1e-5, advantages normalized over each batch, value loss the mean squared error to the GAE return.
- **SAC.** Twin Q critics with target networks (tau 0.005), tanh-squashed Gaussian actor, entropy weight tuned automatically to a target of -4, learning rate 3e-4 (Adam) for all three, replay of 10 million transitions, batch 8,192, two gradient updates per vector step (one step of all 4,096 environments, adding 4,096 transitions), first 1 million steps with uniform random actions and no updates, entropy weight starting at 1.0, actor log standard deviation clamped to [-5, 2], replay storing raw observations normalized when sampled.
- **No tuning inside this protocol.** If either algorithm fails to learn, that is the result. Tuning is a new version of this protocol with the same tuning budget for both.

## Safety gate

Computed by `iron2field.evaluation.safety_gate` and stored in every run record. A run passes the gate on the evaluation scenarios when all three hold:

1. episodes with an exclusion-zone violation: at most 1.0 %;
2. truck contacts: at most 0.01 per episode;
3. spilled material: at most 5 % of delivered material.

## Decision rules (n = 3 per algorithm)

- **Against the scripted reference.** An algorithm beats the scripted reference when all three of its runs pass the gate and each delivers more than 2.907 m^3 per episode. When all three pass the gate and the mean delivery over its runs is at least 90 % of 2.907 m^3, the result is "safer than the reference at comparable delivery". Anything else is "does not beat the reference".
- **PPO against SAC.** One algorithm is better when all three of its runs pass the gate and every one of them ranks above every one of the other's three, ranking a run that fails the gate below any run that passes it and otherwise by mean delivery. No direction is named in advance, so under no difference either algorithm sweeps with probability 2 in 20 (two-sided exact test, p = 0.10). Three runs per side cannot reach p = 0.05 two-sided; this is the strongest claim n = 3 allows. Any other ordering is reported as "no difference shown at n = 3", with all six numbers.
- Every run is reported, including failed ones, each from its run record.

## How a run is made

```bash
export IRON2FIELD_BOARD=rtx-5090-workstation
iron2field train --algo ppo --seed 0 --protocol ppo_vs_sac_v0 \
  --checkpoint-dir /mnt/backup/iron2field/checkpoints
```

The defaults are this protocol's settings: 4,096 environments on the GPU, 100 million steps, validation every 10 million steps, evaluation on seed 1000 with 1,000 scenarios. The record lands in `runs/` with the settings and their SHA-256, the checkpoint's SHA-256, the validation curve and the gate; kept records are copied to `reports/`. `iron2field evaluate --checkpoint <file>` re-runs the evaluation from a checkpoint.
