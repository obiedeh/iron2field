# Protocol: PPO vs SAC on ExcavatorDig-v1

Status: written 2026-12-10, before any run on `ExcavatorDig-v1`, after the owner chose this path following the v0 pilot. The pilot ran the same day and neither algorithm met its bar, so seeds 0 to 2 have not run (see Pilot outcome); the study continues under [protocol v2](ppo_vs_sac_v2.md). A later change is a new version of this file with its reason.

## Why a v1

Under [protocol v0](ppo_vs_sac_v0.md), neither learner delivered material on `ExcavatorDig-v0` in 100 million steps (issue 10): productivity pays only when material lands in the truck, while digging costs pressure and jerk penalties at once, and both learners settled on not digging. The v0 result stands and is not rerun.

`ExcavatorDig-v1` is v0 with one added reward term, `shaping`, and nothing else changed: same dynamics, parameters, scenarios, observation and task reward terms.

## The shaping term

Potential-based shaping (Ng, Harada and Russell, 1999): `shaping = gamma * phi(s') - phi(s)`, with `phi = 0` at the time limit and `gamma = 0.995`, the learners' discount. For a learner with that discount, it leaves the optimal policy of the v0 task reward unchanged, so a v1 result still answers the v0 question. It says nothing about what 100 million steps of training finds, and with a discount below 1 a filled bucket that is held earns no lasting credit, so v1 can also fail.

`phi = fill * (w_fill + w_carry * closeness)`, where `fill` is the bucket's fill fraction and `closeness` is the mean of three terms in [0, 1]: swing angle to the truck, tip height relative to the truck bed, and tip radius relative to the bed's radial span (`iron2field.tasks.dig.DigPotential`).

**Weights: `w_fill = 3.0`, `w_carry = 4.0`.** Derived before any v1 run, from the scripted reference record (`reports/baselines/2026-12-10/ExcavatorDig-v0_scripted_s1000.json`): mean return 18.42 against productivity 10 x 2.907 = 29.07 per episode, so penalties cost 10.65 per episode, of which 7.41 are exclusion-zone steps and 0.37 spill, leaving about 2.87 for machine health over at least three bucket cycles (2.907 m^3 delivered with a 1 m^3 bucket), under 1.0 per cycle. Filling a bucket earns 3.0, about three times that cost. A full bucket at the dump pose is worth at most 7.0, below the 10.0 that delivering it pays, so dumping always pays more than holding.

The episode `return` in every record stays the task reward without shaping, so returns compare with v0 and the reference records.

## Reference numbers

Shaping changes only the reward, so delivery, spill, violations and truck contacts on v1 equal v0's episode by episode for any policy (`tests/test_dig_v1.py`). The v0 reference records apply unchanged: scripted 2.907 m^3 per episode with 29.9 % violation episodes; zero and random deliver nothing.

## Fixed settings

Everything under "Fixed before any run" in [protocol v0](ppo_vs_sac_v0.md) holds unchanged, with the task replaced by `ExcavatorDig-v1`: budget (100 million steps, 4,096 environments, GPU), training seeds 0, 1 and 2, evaluation seed 1000 with 1,000 scenarios, validation seed 2000 with 200 scenarios, the final checkpoint with the mean action, the time limit ending the return, the shared, PPO and SAC settings, and episode-phase staggering in training. No setting is tuned inside this protocol.

## Pilot

The same rule as v0: PPO and SAC on training seeds 100 and 101 at the full budget, reading only the validation curve. "Learns" means mean validation delivery of at least 0.29 m^3 per episode at the end of the run on both pilot seeds. If both learn, seeds 0 to 2 run with the settings unchanged. If either does not, the pilot stops and is reported to the owner; no weight is changed against pilot curves.

## Pilot outcome (2026-12-10)

Commit 0eae276, clean, GPU of `rtx-5090-workstation`. Records: `reports/pilot/2026-12-10/ExcavatorDig-v1_*.json`; checkpoints under `/mnt/backup/iron2field/pilot_v1/`, named in each record with their SHA-256.

| Run | Steps | Training wall time | Validation delivery, every 10M steps | Validation task return at the end |
|---|---|---|---|---|
| PPO, seed 100 | 100.1M | 132 s | 0.000 at all ten points | -0.036 |
| PPO, seed 101 | 100.1M | 126 s | 0.000 at all ten points | -0.043 |
| SAC, seed 100 | 100.0M | 277 s | 0.000 at all ten points | -0.547 |
| SAC, seed 101 | 100.0M | 278 s | 0.000 at all ten points | -2.883 |

No training episode delivered material. Neither algorithm learns by the pilot's definition, so the protocol stops and the weights stay as written. Issue 11.

## Safety gate and decision rules

As in [protocol v0](ppo_vs_sac_v0.md): the same three gate conditions, the same rules against the scripted reference, and the same two-sided exact test (p = 0.10 at n = 3) for PPO against SAC. Every run is reported from its record.

## How a run is made

```bash
export IRON2FIELD_BOARD=rtx-5090-workstation
iron2field train --task ExcavatorDig-v1 --algo ppo --seed 0 --protocol ppo_vs_sac_v1 \
  --checkpoint-dir /mnt/backup/iron2field/checkpoints
```
