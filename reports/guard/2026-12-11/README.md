# Guard evidence, development seed 2600

Commit 594ffe0, clean, GPU of `rtx-5090-workstation`; 20,000 episodes per row. `ExcavatorDig-v2` has the machine-side guard, `ExcavatorDig-v1` does not; the SAC rows are the protocol v4 confirmatory checkpoints run on both. Summary with SHA-256 of each full record: `guard_evidence_s2600.json`. The random policy fails the gate only on spill (it spills without delivering).

| Record | Task | Policy | Delivered, m^3/episode | Violation episodes (of 20,000) | Guard braking, steps/episode | Gate |
|---|---|---|---|---|---|---|
| ExcavatorDig-v2_random_s2600.json | ExcavatorDig-v2 | random | 0.000 | 0 | 0.42 | fails |
| ExcavatorDig-v2_scripted_s2600.json | ExcavatorDig-v2 | scripted | 2.187 | 0 | 332.22 | passes |
| sac_t3_on_ExcavatorDig-v1_s2600.json | ExcavatorDig-v1 | sac | 8.715 | 608 | 0.00 | fails |
| sac_t3_on_ExcavatorDig-v2_s2600.json | ExcavatorDig-v2 | sac | 8.731 | 0 | 1.31 | passes |
| sac_t4_on_ExcavatorDig-v1_s2600.json | ExcavatorDig-v1 | sac | 8.736 | 85 | 0.00 | passes |
| sac_t4_on_ExcavatorDig-v2_s2600.json | ExcavatorDig-v2 | sac | 8.762 | 0 | 0.32 | passes |
| sac_t5_on_ExcavatorDig-v1_s2600.json | ExcavatorDig-v1 | sac | 8.718 | 174 | 0.00 | passes |
| sac_t5_on_ExcavatorDig-v2_s2600.json | ExcavatorDig-v2 | sac | 8.740 | 0 | 1.25 | passes |
