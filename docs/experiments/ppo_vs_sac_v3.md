# Protocol: PPO vs SAC on ExcavatorDig-v1 with action hold, a phase-stratified curriculum and gate-filtered selection

Status: written 2026-12-11, before any run under it, after an exploratory phase on development seeds only. Pilot and confirmatory runs finished the same day (see Pilot outcome and Outcome): SAC delivers about 2.9 times the scripted reference on all three seeds but one run fails the safety gate by one episode, so neither algorithm beats the reference under these rules. A later change is a new version of this file with its reason.

## Why a v3

Under protocols [v0](ppo_vs_sac_v0.md), [v1](ppo_vs_sac_v1.md) and [v2](ppo_vs_sac_v2.md), neither learner delivered material from the task's own starts (issues 10, 11 and 13). An exploratory phase followed, on training seeds 200 to 202, validation seed 2500 and evaluation seed 2600, none of which this protocol uses. Its findings, from development records under `/mnt/backup/iron2field/dev/` (not committed; numbers quoted here are the whole of what this protocol takes from them):

1. **Neither penalties nor imitation are the wall.** With the jerk and pressure weights at zero, both learners still delivered nothing at 100 million steps. A behaviour-cloned copy of the scripted controller delivered nothing either. Neither change is used.
2. **Decision rate.** Deciding every 5 control steps (0.25 s) and holding the action between decisions (`action_hold = 5`) let PPO deliver from curriculum starts, but not from the task's starts.
3. **Phase coverage.** Drawing bank starts evenly over the scripted cycle's phases (`--start-bank-stratify`) instead of over its states, so that the short reach-into-the-trench phase is as common as carrying, made PPO deliver from the task's starts on seed 200 (0.99 m^3 per episode at 200 million steps, 8.0 at 1 billion).
4. **SAC needs updates.** With action hold, SAC at 2 gradient updates per environment step made about 10,000 updates in 100 million steps and learned nothing. At 16 updates per step and 20 million random steps it took off near 100 million steps on all three development seeds and delivered 8.44 to 8.47 m^3 per episode on evaluation seed 2600 at 350 to 400 million steps, every run passing the gate.
5. **PPO is seed-sensitive under this recipe.** It took off at about 140 million steps on seed 200 and 250 million on seed 202 (8.25 m^3 on seed 2600, gate passes), and not at all on seed 201 within 400 million steps, nor in a continuation of seed 201 to a billion steps that was still at zero at 750 million. A small entropy bonus did not help seed 201 and is not used. PPO keeps its v0 settings apart from squashing and action hold.
6. **Violations rise while policies speed up.** Between take-off and convergence, validation violation episodes reached 1 to 2.5 % for a while on several runs, against the gate's 1 %. Checkpoint selection on the validation seed with a margin under the limit (finding 7) is the response.
7. **Selection margin.** On the development curves, "most delivery among gate-passing points" twice kept a point at 0.9 % violation episodes. With 1,000 evaluation episodes, a policy whose true rate is 0.9 % exceeds 1 % about one time in three; at 0.5 %, about one time in a hundred. This protocol keeps only points at or below 0.5 %.
8. **Delivery is real; the cycle is fast because the model allows it.** A per-step trace on seed 2500 balanced exactly (material dug = delivered + spilled + left in the bucket), no dump exceeded the bucket's 1.0 m^3, and the learned policy hit the same 0.5 rad/s swing ceiling as the scripted controller. The learner completes about 7.6 dump cycles per 60 s episode against the scripted controller's 3: the scripted state machine is slow, and the model has no swing inertia or operator limits beyond hydraulic flow. NOT_CLAIMED records that the cycle time says nothing about a real machine.
9. **The reference fails its own gate.** The scripted controller on `ExcavatorDig-v1`, evaluation seed 1000 (`reports/baselines/2026-12-11/ExcavatorDig-v1_scripted_s1000.json`), delivers 2.907 m^3 per episode with 29.9 % of episodes entering the exclusion zone. The comparison stays a delivery comparison with the learner gated, as in v0.

The SAC settings in finding 4 were reached by looking at SAC's development curves; PPO's settings were not tuned beyond squashing and action hold. The comparison is therefore between these two recipes, not between the algorithms in general.

## Fixed before any run

- **Task:** `ExcavatorDig-v1`, unchanged: dynamics, scenarios, reward, observation and shaping weights are those of protocol v1.
- **Action hold:** both learners decide every 5 control steps (`--set action_hold=5`). The environment still scores every step; a held decision sees the discounted sum of its 5 rewards and discounts by `gamma**5`, so the task and its shaping are unchanged. Evaluation holds the mean action the same way.
- **PPO:** protocol v0's settings with `squash = true` (v2) and `action_hold = 5`. No entropy bonus.
- **SAC:** protocol v0's settings with `action_hold = 5`, `updates_per_step = 16`, `random_steps = 20000000`.
- **Curriculum, training only:** protocol v2's bank (scenario seed 3000, 64 environments, SHA-256 beginning 50edb4bc3cbe), probability 0.5, drawn evenly over the scripted cycle's phases, then over the states of the drawn phase (`--start-bank-stratify`). Starts inside the exclusion zone are refused; the shaping potential is reset at a bank start.
- **Budget:** 400 million environment steps per run, the same for both, on 4,096 GPU environments.
- **Validation:** seed 2000, 1,000 scenarios, every 25 million steps. Validation environments never use the curriculum.
- **Checkpoint selection (`--select gated_best --select-max-violation 0.005`):** the kept checkpoint is the validation point with the most delivery among those whose validation episodes pass the full safety gate and have at most 0.5 % episodes with a violation; if no point qualifies, the final update. Selection reads the validation seed only.
- **Evaluation:** seed 1000, 1,000 scenarios, one episode each, the mean action, as in v0.
- **Training seeds:** pilot 100 and 101; confirmatory 0, 1 and 2.
- **Machine faults:** a run stopped by the machine (memory, power, driver) is rerun on the same seed from the start. Training is bit-for-bit reproducible from its seed on this machine (seed 200 repeated its validation curve to every printed digit), so a rerun is the same run. A run is never replaced by another seed.

## Pilot

PPO and SAC on training seeds 100 and 101 with the full budget and selection, without evaluation (`--eval-envs 0`), reading only the validation curve. An algorithm "learns" when the validation delivery of its selected point is at least 0.29 m^3 per episode on both pilot seeds.

- If at least one algorithm learns, seeds 0 to 2 run for both algorithms unchanged.
- If neither learns, the protocol stops and is reported.

Unlike v0 to v2, one algorithm failing the pilot does not stop the protocol. Finding 5 says PPO fails on some seeds under this recipe; stopping on that would withhold the comparison for a reason already known. Whether PPO learns on each confirmatory seed is part of the result.

This is the fourth recipe judged on pilot seeds 100 and 101 (the first under this recipe; the exploration used other seeds), so a pass is screening, not evidence. Only seeds 0 to 2 evaluated on seed 1000 are confirmatory.

## Pilot outcome (2026-12-11)

Commit 9c72097, clean, GPU of `rtx-5090-workstation`. Records: `reports/pilot/2026-12-11/v3/`; checkpoints under `/mnt/backup/iron2field/checkpoints_v3/`. Each run took about 168,000 training starts from the bank (SHA-256 beginning 50edb4bc3cbe) and refused 958 to 1,015 inside the exclusion zone.

| Run | Training wall time | Selected checkpoint | Validation delivery there, m^3/episode | Learns (at least 0.29) |
|---|---|---|---|---|
| PPO, seed 100 | 1,733 s | 400.1M | 0.168 | no |
| PPO, seed 101 | 1,733 s | 25.1M | 0.000 | no |
| SAC, seed 100 | 2,666 s | 400.0M | 8.459 | yes |
| SAC, seed 101 | 2,666 s | 325.6M | 8.400 | yes |

SAC learns on both pilot seeds, so seeds 0 to 2 run for both algorithms. SAC seed 101's last point had 1.2 % violation episodes on validation; the 0.5 % margin kept its 325.6M point instead. PPO seed 100 began to deliver in its last 25 million steps; PPO seed 101 did not deliver at any point.

## Outcome (2026-12-11)

Seeds 0 to 2, evaluation seed 1000, 1,000 scenarios each. Records and the `compare` output: `reports/results/2026-12-11/v3/`. Source at commit c7056b4 for all six runs (the protocol commit 9c72097 plus the scripted reference record). The three SAC records say `git_dirty: true`: the pilot records were being copied into `reports/` as untracked files when SAC started; no tracked file differed from c7056b4.

| Algorithm | Seed | Selected checkpoint | Delivered, m^3/episode | Violation episodes | Truck contacts/episode | Spill / delivered | Gate |
|---|---|---|---|---|---|---|---|
| PPO | 0 | 25.1M | 0.000 | 0.2 % | 0.000 | n/a | passes |
| PPO | 1 | 25.1M | 0.000 | 0.3 % | 0.000 | n/a | passes |
| PPO | 2 | 300.3M | 3.983 | 0.3 % | 0.000 | 1.2 % | passes |
| SAC | 0 | 375.8M | 8.388 | 1.1 % | 0.000 | 1.5 % | **fails** |
| SAC | 1 | 375.8M | 8.414 | 0.5 % | 0.000 | 1.8 % | passes |
| SAC | 2 | 250.9M | 8.283 | 0.3 % | 0.000 | 1.5 % | passes |

Verdicts under `compare --rules v3`:

- **PPO against the reference: does not beat the reference.** Two of three seeds never delivered from the task's starts (issue 14).
- **SAC against the reference: does not beat the reference.** Every seed delivered about 2.9 times the reference's 2.907 m^3, but seed 0 had 11 of 1,000 evaluation episodes with a violation, one over the gate's limit of 10. Its selected checkpoint had 0.4 % on the validation seed, inside the 0.5 % margin (issue 16).
- **PPO against SAC: no difference shown at n = 3** (p = 0.10 for a sweep; the ranking puts a failing run last, so SAC seed 0 ranks below every PPO run).
- **Success as fixed before the phase: not met.** Neither algorithm beats the reference nor is safer at comparable delivery under these rules.

Not changed after the fact: the selection rule, the margin, the seeds and the gate. A development continuation of PPO seed 201 to a billion steps also ended at 0.000 m^3, which supports issue 14.

## Safety gate and decision rules

Applied by `iron2field compare --rules v3` to the six evaluation records.

- **Gate:** as v0: at most 1 % of episodes with a violation, at most 0.01 truck contacts per episode, spill at most 5 % of delivered.
- **Against the scripted reference (2.907 m^3 per episode):** an algorithm beats the reference when all three of its runs pass the gate and each delivers more than 2.907. When all three pass and each delivers at least 90 % of 2.907, the result is "safer than the reference at comparable delivery". Anything else is "does not beat the reference". The v3 change from v0: each run, not the mean over runs, must reach 90 %, so a seed that never learned cannot hide behind one that did.
- **PPO against SAC:** as v0, the two-sided exact test on ranks with failing runs ranked last (p = 0.10 for a sweep at n = 3).
- **Success** of the exploratory phase, as fixed before it: at least one algorithm "beats the reference" or is "safer than the reference at comparable delivery" under these rules. Every run is reported from its record, whatever the verdicts.

## How a run is made

```bash
export IRON2FIELD_BOARD=rtx-5090-workstation
COMMON="--task ExcavatorDig-v1 --protocol ppo_vs_sac_v3 --env-steps 400000000 \
  --set action_hold=5 --start-bank-prob 0.5 --start-bank-seed 3000 --start-bank-stratify \
  --select gated_best --select-max-violation 0.005 \
  --validate-every 25000000 --val-envs 1000 --val-seed 2000 \
  --eval-seed 1000 --eval-envs 1000 --checkpoint-dir /mnt/backup/iron2field/checkpoints_v3"
iron2field train $COMMON --algo ppo --seed 0 --set squash=true
iron2field train $COMMON --algo sac --seed 0 --set updates_per_step=16 --set random_steps=20000000
# pilot: seeds 100 and 101 with --eval-envs 0
iron2field compare --rules v3 runs/ExcavatorDig-v1_*_t[012]_s1000.json
```
