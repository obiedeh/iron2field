# Protocol v5 results, 2026-12-12

Protocol: [`docs/experiments/ppo_vs_sac_v5.md`](../../../../docs/experiments/ppo_vs_sac_v5.md). Every record here is from commit 54d4e75 (the protocol commit) with a clean tree, on `rtx-5090-workstation`.

- `ExcavatorDig-v3_<algo>_t<seed>_s1000.json`: the six confirmatory runs, evaluated on seed 1000 under the whole-arm guard. `compare.md` is `iron2field compare --rules v3` on them.
- `ExcavatorDig-v3_<algo>_t<seed>_unguarded_s1000.json`: the same checkpoints on `ExcavatorDig-v1` (no guard), seed 1000. Secondary; decides nothing.
- `ExcavatorDig-v3_scripted_s1000.json`: the scripted cycle under the whole-arm guard, seed 1000. Second reference; decides nothing.
- `ExcavatorDig-v2_sac_t<seed>_unguarded_arm_s1000.json`: the protocol v4 SAC checkpoints on `ExcavatorDig-v1`, seed 1000, for a like-for-like unguarded comparison. Added after the runs; decides nothing.
- `ExcavatorDig-v1_zero_s1000.json`: a motionless arm on `ExcavatorDig-v1`, seed 1000, to separate the start poses' own arm violations from the policies' (v1 has no start redraw). Added after the runs; decides nothing.
