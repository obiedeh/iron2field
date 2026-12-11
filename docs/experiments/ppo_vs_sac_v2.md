# Protocol: PPO vs SAC on ExcavatorDig-v1 with a start-state curriculum

Status: written 2026-12-10, before any run under it, after the owner approved a start-state curriculum and a fix to PPO's action bounding following the v1 pilot. The pilot ran the same day and neither algorithm met its bar, so seeds 0 to 2 have not run (see Pilot outcome). A later change is a new version of this file with its reason.

## Why a v2

Under protocols [v0](ppo_vs_sac_v0.md) and [v1](ppo_vs_sac_v1.md), neither learner delivered material in 100 million steps (issues 10 and 11). Two findings before this version, from one-off checks (handoff notes, not run records):

1. **PPO stopped exploring for a harness reason.** Its Gaussian means settled at about 2 to 2.8 in three of four action dimensions, past the environment's clamp at 1, with standard deviations of 0.03 to 0.3, so after clamping almost every action was exactly at its bound and the noise did nothing. SAC squashes with tanh and has no such escape. Left as is, PPO would lose the comparison for a reason that is not the algorithm.
2. **Signal exists late in the cycle.** From scripted-cycle states with a loaded bucket near the truck, random actions deliver within 10 s in about one episode in five; from the trench, or loaded away from the truck, in none.

## What changes, and what does not

- **Task:** `ExcavatorDig-v1`, unchanged (the shaped task the owner chose after v0). Dynamics, scenarios, reward, observation and the shaping weights are those of protocol v1.
- **PPO squashing (`squash = true`):** the environment receives `tanh` of PPO's Gaussian sample, as for SAC; the evaluation action is `tanh` of the mean. Every other PPO setting is protocol v0's.
- **Start-state curriculum, training only (`iron2field.algos.curriculum`):**
  - Bank: every state of one scripted episode in 64 environments on scenario seed 3000 (76,736 states), a seed used nowhere else. Its SHA-256 is stored in each record.
  - Only states are copied: valve spools, the command delay line, tip velocity and pressures are zeroed, so no scripted command reaches a learner. The bank follows a swing path that ignores the person, so a bank state whose bucket tip would start inside the episode's exclusion zone is not used, and that row keeps its normal start.
  - On every training reset, each environment starts from a uniformly drawn bank state with probability 0.5, from a stream derived from the training seed. The probability does not change during training.
  - The shaping potential is reset to the start state's value, so a loaded start earns nothing for being loaded.
- **Unchanged:** validation (seed 2000) and evaluation (seed 1000) environments never use the curriculum and start where the task starts, so every number stays paired with the reference records and with v0 and v1. Training delivery counts material the policy did not dig and decides nothing.

## Fixed settings

Everything under "Fixed before any run" in [protocol v0](ppo_vs_sac_v0.md) holds, with the task replaced by `ExcavatorDig-v1` and the two changes above: 100 million steps, 4,096 environments on the GPU, training seeds 0, 1 and 2, evaluation seed 1000 with 1,000 scenarios, validation seed 2000 with 200 scenarios, the final checkpoint with the mean action, the time limit ending the return, the shared, PPO and SAC settings, and episode-phase staggering. No setting is tuned inside this protocol.

## Pilot

The same rule as v0 and v1: PPO and SAC on training seeds 100 and 101 at the full budget, reading only the validation curve. "Learns" means mean validation delivery of at least 0.29 m^3 per episode at the end of the run on both pilot seeds. If both learn, seeds 0 to 2 run unchanged. If either does not, the pilot stops and is reported to the owner.

This is the third recipe judged on the same pilot seeds and validation scenarios, so a pass is screening, not evidence. Only seeds 0 to 2 evaluated on seed 1000 are confirmatory.

## Pilot outcome (2026-12-10)

Commit 172c132, clean, GPU of `rtx-5090-workstation`. Records: `reports/pilot/2026-12-10/v2/`; checkpoints under `/mnt/backup/iron2field/pilot_v2/`. Each record names the bank (SHA-256 beginning 50edb4bc3cbe) and how many training starts it replaced: about 43,700 per run, with 252 to 266 refused because the bucket tip would have started inside the exclusion zone.

| Run | Steps | Training wall time | Validation delivery, every 10M steps | Validation task return at the end |
|---|---|---|---|---|
| PPO (squashed), seed 100 | 100.1M | 139 s | 0.000 at all ten points | -0.034 |
| PPO (squashed), seed 101 | 100.1M | 136 s | 0.000 at all ten points | -0.019 |
| SAC, seed 100 | 100.0M | 287 s | 0.000 at all ten points | -0.703 |
| SAC, seed 101 | 100.0M | 288 s | 0.000 at all ten points | -0.977 |

Training episodes now deliver a little (logged means up to 0.16 m^3 per episode), most likely from starts with a loaded bucket, but no policy delivers from the task's own starts. Neither algorithm learns by the pilot's definition, so the protocol stops. Issue 13.

## Safety gate and decision rules

Applied by `iron2field compare` to the evaluation records. As in [protocol v0](ppo_vs_sac_v0.md): the same three gate conditions, the same rules against the scripted reference (2.907 m^3 per episode), and the same two-sided exact test (p = 0.10 at n = 3) for PPO against SAC. Every run is reported from its record.

## How a run is made

```bash
export IRON2FIELD_BOARD=rtx-5090-workstation
iron2field train --task ExcavatorDig-v1 --algo ppo --seed 0 --protocol ppo_vs_sac_v2 \
  --set squash=true --start-bank-prob 0.5 --start-bank-seed 3000 \
  --checkpoint-dir /mnt/backup/iron2field/checkpoints
iron2field train --task ExcavatorDig-v1 --algo sac --seed 0 --protocol ppo_vs_sac_v2 \
  --start-bank-prob 0.5 --start-bank-seed 3000 \
  --checkpoint-dir /mnt/backup/iron2field/checkpoints
```
