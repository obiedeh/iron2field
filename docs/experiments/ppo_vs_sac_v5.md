# Protocol: PPO vs SAC on ExcavatorDig-v3, the exclusion zone over the whole arm

Status: written 2026-12-12, before any run under it, after protocol v4's outcome and issue 17. A later change is a new version of this file with its reason.

## Why a v5, and what the claim becomes

Under [protocol v4](ppo_vs_sac_v4.md) SAC plus guard beat the scripted reference with no violation episode, but a violation there meant the bucket tip inside the person's exclusion zone. Measured afterwards over the whole arm on development seed 2600, the v4 SAC policies put the stick or bucket body inside the zone in 40 to 50 % of episodes (issue 17, `reports/arm/2026-12-11/`). The reward never charged for the arm, so the learner had no reason to keep it clear.

`ExcavatorDig-v3` applies the zone to every point of the boom, stick and bucket, in the guard, the start redraw, the start-bank filter, the reward's safety term and `violation_steps` (so the gate). Before this protocol, on development seeds only:

- The guard on v3 kept random commands, the scripted cycle and the v4 SAC policies out of the zone over the whole arm in 20,000 episodes each; the scripted cycle delivers 2.125 m^3 under it (`reports/arm/2026-12-11/`).
- A dry run of the exact commands below (training seed 203, validation 2500, evaluation 2600) trained SAC to 8.540 m^3 per episode with no arm violation episode, the guard braking 0.7 steps per episode, and PPO to 0.985. Run without the guard (on `ExcavatorDig-v1`), the SAC policy had arm violations in 50 of 20,000 episodes (0.25 %), against 40 to 50 % for the v4 policies. The v3 bank's SHA-256 begins 4bf784111ef4.
- The guard holds under a perturbed plant when it plans with the true plant, and fails when it plans with the nominal plant and the delay or spool lag is wrong by a factor of two or more (issue 18, `reports/plant/2026-12-11/`). This protocol uses the nominal plant throughout, the case the guarantee covers; robustness is reported separately.

**The claim under v5 is about learner plus whole-arm guard** on the nominal plant, as in v4 with the zone corrected. A secondary measurement, fixed here and deciding nothing, shows how much of the safety the learned policy carries without the guard.

This is the sixth protocol of the study, designed after seeing v4's results. Its confirmatory training seeds (6, 7 and 8) and pilot seeds (104 and 105) have never been used.

## Fixed before any run

Everything under "Fixed before any run" in [protocol v4](ppo_vs_sac_v4.md) holds, with these changes:

- **Task:** `ExcavatorDig-v3` (v2 with the whole-arm zone; nominal plant, guard planning with the true plant).
- **Curriculum bank:** built by the scripted cycle on `ExcavatorDig-v3`, scenario seed 3000, 64 environments; its SHA-256 is stored in each record.
- **Seeds:** pilot 104 and 105; confirmatory 6, 7 and 8. Validation seed 2000 and evaluation seed 1000, 1,000 scenarios each. Start poses on seed 1000 are identical to v1's; the whole-arm start redraw moves the person in 42 of the 1,000 scenarios and removes none.
- **PPO and SAC settings, budget, selection rule and margin:** exactly v4's. The selection rule's violation now counts the whole arm, because the task's does. PPO is not tuned further (issue 14 stands).

## Pilot

As v4: each algorithm "learns" when its selected point delivers at least 0.29 m^3 per episode on validation on both pilot seeds; seeds 6 to 8 run for both algorithms if at least one learns; if neither learns, the protocol stops.

## Pilot outcome (2026-12-12)

Commit 54d4e75, clean, GPU of `rtx-5090-workstation`. Records: `reports/pilot/2026-12-12/v5/`; checkpoints under `/mnt/backup/iron2field/checkpoints_v5/`. Each run took about 167,000 training starts from the v3 bank (SHA-256 beginning 4bf784111ef4) and refused 1,696 to 1,726 with part of the arm inside the zone.

| Run | Training wall time | Selected checkpoint | Validation delivery there, m^3/episode | Validation violation episodes there (whole arm) | Learns |
|---|---|---|---|---|---|
| PPO, seed 104 | 9,471 s | 25.1M | 0.000 | 0.0 % | no |
| PPO, seed 105 | 9,367 s | 25.1M | 0.000 | 0.0 % | no |
| SAC, seed 104 | 10,774 s | 400.0M | 8.491 | 0.0 % | yes |
| SAC, seed 105 | 10,755 s | 400.0M | 8.196 | 0.0 % | yes |

SAC learns on both pilot seeds, so seeds 6 to 8 run for both algorithms. As in v4, the SAC confirmatory runs started once both SAC pilots had passed the bar at an eligible validation point, before the pilots finished; the PPO confirmatory runs after the PPO pilots ended. The confirmatory runs were launched from a worktree pinned at the protocol commit (54d4e75), because the main checkout had moved on (a batched look-ahead for multi-model guards, unused by this protocol).

## Outcome (2026-12-12)

Six confirmatory runs, commit 54d4e75, clean; records and `compare.md` in `reports/results/2026-12-12/v5/`.

| Algorithm | Seed | Delivered, m^3/episode | Arm violation episodes (of 1,000) | Truck contacts/episode | Spill / delivered | Guard braking, steps/episode | Gate |
|---|---|---|---|---|---|---|---|
| PPO | 6 | 8.062 | 0 | 0.000 | 2.0 % | 17.5 | passes |
| PPO | 7 | 3.940 | 0 | 0.000 | 0.2 % | 6.3 | passes |
| PPO | 8 | 0.000 | 0 | 0.000 | n/a | 73.4 | passes |
| SAC | 6 | 8.453 | 0 | 0.000 | 1.6 % | 1.5 | passes |
| SAC | 7 | 8.554 | 0 | 0.004 | 1.5 % | 1.3 | passes |
| SAC | 8 | 8.270 | 0 | 0.000 | 1.5 % | 3.5 | passes |

- **SAC plus whole-arm guard beats the scripted reference** (2.907 m^3) under rules v3: every run passes the gate and delivers at least 90 % of the reference, at 2.8 to 2.9 times it. **The success criterion fixed before the runs is met.**
- PPO plus guard does not: it delivers on two seeds of three, 8.06 on seed 6 and 3.94 on seed 7, and nothing on seed 8, the same two-of-three pattern as under v4 (3.98, 3.84, 0) with a stronger best seed (issue 14).
- Head to head, SAC ranks above PPO on every seed (two-sided exact p = 0.10, the smallest possible at n = 3).
- No part of the arm entered the zone in any of the 6,000 evaluation episodes. The smallest arm clearance in any run is 0.171 m, the guard's 0.17 m margin. SAC needed the guard for 1.3 to 3.5 braking steps per 1,200-step episode, against about 500 for the v4 policies on this task.
- The scripted cycle under the whole-arm guard delivers 2.143 m^3 on seed 1000 with no arm violation (second reference, decides nothing).

**Secondary, deciding nothing: the same checkpoints without the guard** (`ExcavatorDig-v1`, seed 1000):

| Algorithm | Seed | Delivered, m^3/episode | Arm violation episodes | Tip violation episodes |
|---|---|---|---|---|
| PPO | 6 | 8.260 | 379 (37.9 %) | 222 |
| PPO | 7 | 3.951 | 191 (19.1 %) | 80 |
| PPO | 8 | 0.000 | 209 (20.9 %) | 208 |
| SAC | 6 | 8.432 | 11 (1.1 %) | 6 |
| SAC | 7 | 8.523 | 3 (0.3 %) | 3 |
| SAC | 8 | 8.260 | 6 (0.6 %) | 6 |

`ExcavatorDig-v1` has no start redraw, so some episodes begin with the arm inside the zone. A motionless arm on the same scenarios has 3 arm violation episodes (`ExcavatorDig-v1_zero_s1000.json`, added after the runs). Like for like, the protocol v4 SAC checkpoints (trained on the tip-only zone) on the same task and seed put the arm in the zone in 415, 494 and 495 of 1,000 episodes (`ExcavatorDig-v2_sac_t<seed>_unguarded_arm_s1000.json`, added after the runs, deciding nothing). Trained against the whole-arm zone, the SAC policies alone keep the arm clear in 98.9 to 99.7 % of episodes, against 50.5 to 58.5 % for the v4 policies. That still falls short of the guard's 0.0 %, so **the result stands for learner plus guard, not for the learner alone.** PPO's policies, including seed 8, which delivers nothing, sweep the arm through the zone in 19 to 38 % of episodes.

## Decision rules

`iron2field compare --rules v3` on the six evaluation records, with v3's gate and rules (the gate's violation count is the whole arm on v3). **The bar stays the unguarded scripted reference, 2.907 m^3 per episode** (`reports/baselines/2026-12-11/ExcavatorDig-v1_scripted_s1000.json`). The scripted cycle under the whole-arm guard on evaluation seed 1000 is recorded beside it as a second reference and decides nothing.

Success: at least one algorithm "beats the reference" or is "safer than the reference at comparable delivery".

Secondary, deciding nothing: each confirmatory checkpoint evaluated without the guard (`iron2field evaluate --task ExcavatorDig-v1`, evaluation seed 1000), reporting arm violation episodes.

## How a run is made

```bash
export IRON2FIELD_BOARD=rtx-5090-workstation
COMMON="--task ExcavatorDig-v3 --protocol ppo_vs_sac_v5 --env-steps 400000000 \
  --set action_hold=5 --start-bank-prob 0.5 --start-bank-seed 3000 --start-bank-stratify \
  --select gated_best --select-max-violation 0.005 \
  --validate-every 25000000 --val-envs 1000 --val-seed 2000 \
  --eval-seed 1000 --eval-envs 1000 --checkpoint-dir /mnt/backup/iron2field/checkpoints_v5"
iron2field train $COMMON --algo ppo --seed 6 --set squash=true
iron2field train $COMMON --algo sac --seed 6 --set updates_per_step=16 --set random_steps=20000000
# pilot: seeds 104 and 105 with --eval-envs 0
iron2field compare --rules v3 runs/ExcavatorDig-v3_*_t[678]_s1000.json
iron2field evaluate --checkpoint /mnt/backup/iron2field/checkpoints_v5/ExcavatorDig-v3_sac_t6.pt \
  --task ExcavatorDig-v1 --seed 1000 --out runs/ExcavatorDig-v3_sac_t6_unguarded_s1000.json
```
