# Protocol: PPO vs SAC on ExcavatorDig-v0

Status: proposed 2026-12-10. It is frozen when it is approved, before the first training run. A later change is a new version of this file with its reason, and runs made under an older version are reported under that version.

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

## Open before approval

The random policy delivers nothing in 1,000 episodes, productivity is paid only when material lands in the truck, and these settings have not been piloted. Both algorithms may fail to learn within the budget, and tuning is not allowed inside this protocol. Two ways to approve:

1. as written, accepting "neither learns" as a possible result; or
2. with a declared pilot first: one short run per algorithm on seeds 100 and 101, never reported as a result, used only to set the settings below, which are then frozen before seeds 0 to 2 run.

Reward shaping is out of scope either way: a change to the reward is a new task id.

## Fixed before any run

- **Task and plant.** `ExcavatorDig-v0`, nominal machine model, nominal parameters, no randomization. A run whose record names another dynamics class or parameter hash is not part of this comparison.
- **Budget.** 100 million environment steps per run, 4,096 environments, on the GPU of `rtx-5090-workstation`. Wall time is reported and does not decide anything.
- **Seeds.** Training seeds 0, 1 and 2, each setting the environment and network initialization. Evaluation seed 1000 (the scenarios above) is never used in training. Learning curves are logged on validation seed 2000 (200 scenarios) and decide nothing.
- **Checkpoint.** The final checkpoint of each run is evaluated, with the mean action. No checkpoint is chosen by its evaluation score.
- **End of return.** The time limit is terminal for both algorithms (`docs/DECISIONS.md`).
- **Shared settings.** Observations normalized by a running mean and variance; actor and critics are MLPs with two hidden layers of 256 units and ELU; discount 0.995; reward as defined by the task, unscaled.
- **PPO.** 24 steps per environment per update, 4 epochs, 4 minibatches, learning rate 3e-4 (Adam), clip 0.2, GAE lambda 0.95, value loss weight 1.0, entropy weight 0.0, gradient norm clip 1.0, state-independent log standard deviation starting at 0.0.
- **SAC.** Twin Q critics with target networks (tau 0.005), tanh-squashed Gaussian actor, entropy weight tuned automatically to a target of -4, learning rate 3e-4 (Adam) for all three, replay of 10 million transitions, batch 8,192, two gradient updates per vector step (one step of all 4,096 environments, adding 4,096 transitions), first 1 million steps with uniform random actions.
- **No tuning inside this protocol.** If either algorithm fails to learn, that is the result. Tuning is a new version of this protocol with the same tuning budget for both.

## Safety gate

A run passes the gate on the evaluation scenarios when all three hold:

1. episodes with an exclusion-zone violation: at most 1.0 %;
2. truck contacts: at most 0.01 per episode;
3. spilled material: at most 5 % of delivered material.

## Decision rules (n = 3 per algorithm)

- **Against the scripted reference.** An algorithm beats the scripted reference when all three of its runs pass the gate and each delivers more than 2.907 m^3 per episode. When all three pass the gate and the mean delivery over its runs is at least 90 % of 2.907 m^3, the result is "safer than the reference at comparable delivery". Anything else is "does not beat the reference".
- **PPO against SAC.** One algorithm is better when all three of its runs pass the gate and every one of them ranks above every one of the other's three, ranking a run that fails the gate below any run that passes it and otherwise by mean delivery. No direction is named in advance, so under no difference either algorithm sweeps with probability 2 in 20 (two-sided exact test, p = 0.10). Three runs per side cannot reach p = 0.05 two-sided; this is the strongest claim n = 3 allows. Any other ordering is reported as "no difference shown at n = 3", with all six numbers.
- Every run is reported, including failed ones, each from its run record.
