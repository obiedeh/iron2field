# Protocol: PPO vs SAC on ExcavatorDig-v2, learner plus machine-side guard

Status: written 2026-12-11, before any run under it, after protocol v3's outcome. Pilot and confirmatory runs finished the same day (see Pilot outcome and Outcome): SAC plus guard beats the scripted reference on all three seeds with no violation; PPO plus guard does not. A later change is a new version of this file with its reason.

## Why a v4, and what the claim becomes

Under [protocol v3](ppo_vs_sac_v3.md) SAC delivered 8.28 to 8.41 m^3 per episode on all three confirmatory seeds against the scripted reference's 2.907, but seed 0 failed the safety gate with 11 violation episodes in 1,000 (limit 10), so neither algorithm beat the reference (issue 16). On development seed 2600 only (20,000 episodes per policy; evaluation seed 1000's episodes were not opened), the violations had two causes:

1. **The reward makes a short violation worth it.** The task pays 10 per m^3 delivered and charges 1 per step inside the zone. SAC seed 0's violations started a median 58 s into the 60 s episode, with a loaded bucket swinging toward the truck: a last bucket for about three steps inside. Its rate on the development seed was 0.78 %; the 0.4 % that selected it was read off the same validation episodes that chose it. Reward weights are the owner's to change, and a learned policy that is safe only by its reward stays a statistical claim.
2. **Some episodes start inside the zone.** In 0.15 to 0.17 % of episodes the start pose already puts the bucket tip inside the zone, so the first step is a violation no controller can avoid.

Protocol v4 therefore changes the system, not the learner: `ExcavatorDig-v2` puts a machine-side guard between every controller and the valves (`iron2field.safety.guard`; architecture in `docs/architecture.md`), and redraws people placed within 1 m of the start pose. Before any training under v4 the guard was shown on development seed 2600, 20,000 episodes each: random commands and the scripted cycle had no violation (the scripted cycle, which enters the zone in about 30 % of episodes without the guard, delivers 2.19 m^3 with it); the v3 SAC checkpoints, trained without the guard, delivered 8.01 to 8.09 with no violation.

**The claim under v4 is about learner plus guard**, the way a production machine would ship a learned controller: an unverified policy over a simple, checkable safety function. It is not a claim that the learned policy alone is safe.

A dry run of the exact commands below on development seeds (training 203, validation 2500, evaluation 2600) trained both learners with the guard in the loop: SAC delivered 8.681 m^3 per episode and PPO 3.981, both with no violation episode and the gate passing; the guard braked on average 1.2 steps per SAC episode. The guarded bank's SHA-256 begins d034f7eb1377.

This is the fifth protocol of the study and it was designed after seeing v3's confirmatory results. Its confirmatory training seeds (3, 4 and 5) and pilot seeds (102 and 103) have never been used.

## Fixed before any run

Everything under "Fixed before any run" in [protocol v3](ppo_vs_sac_v3.md) holds, with these changes:

- **Task:** `ExcavatorDig-v2` (v1's dynamics, scenarios, reward, observation and shaping, plus the guard and the start-clearance redraw). The guard acts identically in training, validation and evaluation, and on every control step inside an action hold.
- **Curriculum bank:** built by the scripted cycle on `ExcavatorDig-v2` (so under the guard), scenario seed 3000, 64 environments; its SHA-256 is stored in each record.
- **Seeds:** pilot 102 and 103; confirmatory 3, 4 and 5. Validation seed 2000 and evaluation seed 1000, 1,000 scenarios each, as before. Start poses on seed 1000 are identical to v1's; the start-clearance redraw moves the person in 42 of the 1,000 scenarios, so 958 scenarios pair exactly with the v1 records.
- **PPO and SAC settings, budget, selection rule and margin:** exactly v3's. PPO is not tuned further (issue 14 stands).

## Pilot

As v3: each algorithm "learns" when its selected point delivers at least 0.29 m^3 per episode on validation on both pilot seeds; seeds 3 to 5 run for both algorithms if at least one learns; if neither learns, the protocol stops.

## Pilot outcome (2026-12-11)

Commit ac0c665, clean, GPU of `rtx-5090-workstation`. Records: `reports/pilot/2026-12-11/v4/`; checkpoints under `/mnt/backup/iron2field/checkpoints_v4/`. Each run took about 167,000 training starts from the guarded bank (SHA-256 beginning d034f7eb1377) and refused 1,744 to 1,803 inside the exclusion zone.

| Run | Training wall time | Selected checkpoint | Validation delivery there, m^3/episode | Validation violation episodes there | Learns |
|---|---|---|---|---|---|
| PPO, seed 102 | 11,850 s | 25.1M | 0.000 | 0.0 % | no |
| PPO, seed 103 | 11,856 s | 25.1M | 0.000 | 0.0 % | no |
| SAC, seed 102 | 13,166 s | 375.8M | 8.735 | 0.0 % | yes |
| SAC, seed 103 | 13,056 s | 350.2M | 8.758 | 0.0 % | yes |

SAC learns on both pilot seeds, so seeds 3 to 5 run for both algorithms. The SAC confirmatory runs were started once both SAC pilots had passed 0.29 m^3 at an eligible validation point (from that point the selected point cannot fall below the bar), before the pilots finished; the PPO confirmatory runs after the PPO pilots ended. Wall times are long because up to eight runs shared the GPU.

## Outcome (2026-12-11)

Seeds 3 to 5, evaluation seed 1000, 1,000 scenarios each. Records and the `compare` output: `reports/results/2026-12-11/v4/`. All six runs from commit ac0c665 with a clean tree.

| Algorithm | Seed | Selected checkpoint | Delivered, m^3/episode | Violation episodes | Truck contacts/episode | Spill / delivered | Guard braking, steps/episode | Gate |
|---|---|---|---|---|---|---|---|---|
| PPO | 3 | 400.1M | 3.983 | 0.0 % | 0.000 | 0.6 % | 5.7 | passes |
| PPO | 4 | 400.1M | 3.844 | 0.0 % | 0.000 | 0.5 % | 3.3 | passes |
| PPO | 5 | 50.1M | 0.000 | 0.0 % | 0.000 | n/a | 38.0 | passes |
| SAC | 3 | 400.0M | 8.725 | 0.0 % | 0.000 | 1.6 % | 1.7 | passes |
| SAC | 4 | 375.8M | 8.759 | 0.0 % | 0.000 | 1.6 % | 0.3 | passes |
| SAC | 5 | 350.2M | 8.736 | 0.0 % | 0.000 | 1.6 % | 1.9 | passes |

Verdicts under `compare --rules v3`:

- **SAC plus guard against the reference: beats the reference.** Each run passes the gate and delivers 8.73 to 8.76 m^3 per episode against 2.907, about three times the scripted cycle, with no violation episode in 3,000. The guard braked on average 0.3 to 1.9 of 1,200 steps per episode. Those few steps matter: run without the guard on `ExcavatorDig-v1` (development seed 2600, 20,000 episodes each), the same three checkpoints deliver 8.72 to 8.74 m^3 with violation episodes of 3.04 %, 0.43 % and 0.87 %, so seed 3 alone would fail the gate. Records: `reports/guard/2026-12-11/`. The policies are not safe by themselves; the system of policy and guard is.
- **PPO plus guard against the reference: does not beat the reference.** Two seeds delivered 3.98 and 3.84, above the bar; seed 5 never delivered from the task's starts (issue 14).
- **PPO against SAC: SAC better** (every SAC run ranks above every PPO run; two-sided exact p = 0.10, the smallest this design can give at n = 3).
- **Second reference:** the guarded scripted cycle delivers 2.211 m^3 on the same seed with the gate passing.
- **Success under this protocol's own criterion, written before its runs: met.** The exploratory phase's one-shot criterion belonged to protocol v3 and was not met there; that result stands.

What this does and does not establish is in NOT_CLAIMED: it is a simulation result for the nominal plant, the guard's guarantee assumes the model that moves the machine is the model it looks ahead with, and the cycle time says nothing about a real machine.

## Finding after the outcome (2026-12-11)

Not part of the protocol, recorded so the outcome is read correctly. The zone in `ExcavatorDig-v2` covers the bucket tip only. Measured afterwards over the whole arm on development seed 2600, the SAC checkpoints above put the stick or bucket body inside the zone in 40 to 50 % of episodes, while the guarded scripted cycle does not (issue 17, `reports/arm/2026-12-11/`). The verdict stands as a statement about the tip-only zone; it is not evidence that the arm stayed clear of the person. `ExcavatorDig-v3` applies the zone to the whole arm.

## Decision rules

`iron2field compare --rules v3` on the six evaluation records, with v3's gate and rules. **The bar stays the unguarded scripted reference, 2.907 m^3 per episode** (`reports/baselines/2026-12-11/ExcavatorDig-v1_scripted_s1000.json`), the number every earlier protocol used. The guarded scripted cycle on evaluation seed 1000 (2.211 m^3, gate passes, `reports/baselines/2026-12-11/ExcavatorDig-v2_scripted_s1000.json`) is reported beside it as a second reference and decides nothing.

Success, as in v3: at least one algorithm "beats the reference" or is "safer than the reference at comparable delivery".

## How a run is made

```bash
export IRON2FIELD_BOARD=rtx-5090-workstation
COMMON="--task ExcavatorDig-v2 --protocol ppo_vs_sac_v4 --env-steps 400000000 \
  --set action_hold=5 --start-bank-prob 0.5 --start-bank-seed 3000 --start-bank-stratify \
  --select gated_best --select-max-violation 0.005 \
  --validate-every 25000000 --val-envs 1000 --val-seed 2000 \
  --eval-seed 1000 --eval-envs 1000 --checkpoint-dir /mnt/backup/iron2field/checkpoints_v4"
iron2field train $COMMON --algo ppo --seed 3 --set squash=true
iron2field train $COMMON --algo sac --seed 3 --set updates_per_step=16 --set random_steps=20000000
# pilot: seeds 102 and 103 with --eval-envs 0
iron2field compare --rules v3 runs/ExcavatorDig-v2_*_t[345]_s1000.json
```
