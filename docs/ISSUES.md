# Issues log

Every error, its cause and its fix, in the order found. Entries are never
removed or rewritten; a later entry corrects an earlier one.

## 2026-12-10: dig task bring-up

1. **Bucket curl direction modelled as a face shovel.** First version held
   material when the bucket teeth pointed above horizontal outward, which made
   curling (increasing bucket angle) move the tip away from the machine: a face
   shovel, not a backhoe. The scripted cycle lost about 1.3 m^3 per 60 s
   episode while curling above ground. Cause: cavity direction not derived from
   the curl direction. Fix: backhoe convention, curl is decreasing bucket
   angle, the cavity faces (bucket angle - pi/2) and holds material while
   -cos(bucket angle) is at least 0.2. Spill in the scripted cycle fell to
   about 0.01 m^3 per episode (16 environments, seed 0).
2. **Dump past the truck bed.** The scripted dump pose swung the tip out to
   about 8.2 m radius, past the bed edge at 8.0 m, so 0.78 m^3 counted as
   spilled. Cause: controller pose, not physics. Fix: carry pose with the stick
   further in.
3. **Stall chatter in deep cuts.** Cutting resistance is computed against the
   tip's previous velocity. When the bucket stalls at relief (seen curling at
   1.4 m depth, bucket cylinder at 1.16 of relief pressure), velocity drops to
   zero, the next step sees no resistance and moves, and the cylinder
   alternates. Open: resistance against the commanded direction, or an
   implicit solve. Pressure fractions above 1.0 in the records are the load
   the relief setting cannot hold, not a real pressure.
4. **Stick and bucket driven on the rod side.** After the backhoe change,
   crowd and curl were decreasing joint angles, but extension still mapped to
   increasing angles, so digging retracted the stick and bucket cylinders onto
   their smaller rod areas. The 1.16-of-relief stall in item 3 was a rod-side
   figure. Cause: unsigned moment arms. Fix: signed moment arms, so extension
   crowds the stick and curls the bucket on the cap side, with a test.
5. **Bucket filled in any direction.** Fill accrued on tip speed regardless of
   direction, so plunging teeth-first filled the bucket; the scripted drag
   lasted 4 steps because the reach had already filled it. Fix: fill counts
   only tip motion toward the cavity opening. Scripted drag now takes about
   75 steps per episode (16 environments, seed 0).
6. **Item 3 fixed.** Cutting resistance now opposes the motion the current
   spool openings would produce under gravity alone, so a stalled cylinder
   keeps meeting the soil. The reward and observations clamp the pressure
   fraction at 1.2; values above 1.0 still mean a stall.

## 2026-12-10: contracts before training

7. **A seed drew different scenarios on CPU and GPU.** The scenario generator
   lived on the environment's device, and torch's CUDA and CPU generators give
   different streams, so seed 1000 produced different start states on the GPU.
   Found on the first GPU run: with 16 environments the scripted cycle
   delivered 0 m^3 in 2 of them on the GPU and in none on the CPU. Cause:
   device-dependent scenarios, not GPU physics. Fix: scenarios are drawn on a
   CPU generator and moved to the device. With 100 environments at seed 1000,
   per-episode results now match between CPU and GPU within 1e-6 m^3; CPU
   rollouts are unchanged bit for bit.
8. **The scripted cycle is not a complete baseline.** Over 4,096 start states
   for each of seeds 0, 1 and 2 on the GPU, it delivers under 1 m^3 in 1.1 %,
   0.6 % and 0.7 % of them (low boom with an open bucket), and it ignores the
   person, entering the exclusion zone in about 30 % of episodes. Open, on
   purpose: it stays the fixed reference, and a learned policy must beat it on
   delivery and on safety.
9. **Items 7 and 8 quoted numbers without run records.** The GPU failure
   rates in item 8 (1.1 %, 0.6 %, 0.7 % over 4,096 starts per seed), its
   "about 30 %", and the 100-environment comparison in item 7 came from
   one-off scripts, not records. The recorded figures are: scripted policy
   on evaluation seed 1000, 1,000 scenarios, delivers under 1 m^3 in 0.6 % of
   episodes and enters the exclusion zone in 29.9 %
   (`reports/baselines/2026-12-10/ExcavatorDig-v0_scripted_s1000.json`); the
   same evaluation on the GPU
   (`ExcavatorDig-v0_scripted_s1000_cuda.json`) matches it episode by
   episode within the records' rounding of 1e-6. Fix: numbers are quoted from
   records only.

## 2026-12-10: PPO vs SAC pilot

10. **Neither learner delivers material on `ExcavatorDig-v0`.** In the
    declared pilot (PPO and SAC, seeds 100 and 101, 100 million steps each,
    protocol settings), validation delivery is 0.000 m^3 at every checkpoint
    of all four runs, and no training episode delivers
    (`reports/pilot/2026-12-10/`). Validation return ends between -0.064 and
    -0.036: the policies learn to avoid the pressure, jerk and safety
    penalties without completing a dig, since productivity pays only when
    material lands in the truck. Both learners pass a positive control on a
    dense-reward task (`tests/test_learners_learn.py`), which rules out a
    learner that cannot learn at all. Nothing is tuned inside v0. Next step:
    `ExcavatorDig-v1` with potential-based shaping under protocol v1
    (decision log).
11. **Potential-based shaping alone does not get either learner to deliver.**
    In the v1 pilot (`ExcavatorDig-v1`, same seeds, budget and settings as
    the v0 pilot), validation delivery is 0.000 m^3 at every checkpoint of all
    four runs and no training episode delivers
    (`reports/pilot/2026-12-10/ExcavatorDig-v1_*.json`). PPO's task return
    ends near zero as in v0; SAC's ends lower (-0.547 and -2.883), so it
    moves more but completes no cycle. Nothing is tuned inside v1. Next
    step: protocol v2 (decision log).
12. **PPO's exploration was removed by the action clamp.** PPO samples an
    unbounded Gaussian and the environment clamps commands to [-1, 1]. In
    the v0 and v1 pilot checkpoints the means sat at about 2 to 2.8 in three
    of four dimensions with standard deviations of 0.03 to 0.3, so nearly
    every clamped action was at its bound and the noise had no effect (a
    one-off check, not a run record). SAC squashes with tanh and was not
    affected, so the comparison was biased against PPO. Fix: `PPOSettings.
    squash`, on under protocol v2; v0 and v1 records keep `squash = false`
    in their settings.
13. **A start curriculum and squashed PPO still do not reach delivery from
    the task's starts.** In the v2 pilot (`ExcavatorDig-v1`, half of training
    episodes started from scripted-cycle states, PPO squashed), validation
    delivery is 0.000 m^3 at every checkpoint of all four runs
    (`reports/pilot/2026-12-10/v2/`). Training episodes deliver small amounts,
    consistent with dumping buckets that started loaded. Three protocols
    have now been judged on the same pilot seeds and validation scenarios.
    Open: the owner's decision.

    Closed 2026-12-11 by protocol v3: action hold plus a phase-stratified
    curriculum reach delivery from the task's starts on development seeds.

## 2026-12-11: exploratory phase before protocol v3

14. **PPO is seed-sensitive under the v3 recipe.** On development seeds 200
    and 202 PPO took off at about 140 and 250 million steps; on seed 201 it
    delivered only from curriculum starts and never from the task's starts,
    with entropy falling steadily, through 750 million steps of a billion-step
    continuation. An entropy bonus of 0.002 did not change that by 400
    million steps; 0.01 drove entropy up without delivery. SAC took off on
    all three seeds. Open: protocol v3 reports PPO per seed; a fix is future
    work. Under protocols v4 and v5 PPO delivered on two seeds of three
    each time (v5: 8.06, 3.94 and 0 m^3 per episode); still open.
15. **Violations rise while a policy speeds up its cycle.** Several runs
    crossed the 1 % violation-episode limit on validation for a stretch
    between take-off and convergence. Protocol v3 selects the checkpoint on
    the validation seed with a 0.5 % margin. Open: a learner that never
    crosses, for example a cost-constrained one.
16. **A validation margin did not hold on the evaluation seed.** SAC seed 0
    under protocol v3 was selected at 0.4 % violation episodes on validation
    seed 2000 and showed 1.1 % (11 of 1,000) on evaluation seed 1000, failing
    the gate by one episode. Selection on a noisy rate near the limit is not a
    safety mechanism. Open: make the policy safe by construction (a runtime
    shield on the swing, or a cost-constrained learner) instead of choosing a
    checkpoint that happened to look safe.
    Addressed 2026-12-11 by `ExcavatorDig-v2` and protocol v4: with the
    machine-side guard, six confirmatory runs had no violation episode in
    6,000. A learned policy that is safe without the guard remains open.

## 2026-12-11: after protocol v4

17. **The exclusion zone covered the bucket tip only, and SAC used the
    gap.** Through `ExcavatorDig-v2` a violation, the guard and the start
    filter all tested the bucket tip. Measured afterwards over the whole
    arm on development seed 2600 (`reports/arm/2026-12-11/`), the three
    protocol v4 SAC checkpoints put the stick or bucket body inside the zone
    in 8,042, 9,851 and 9,935 of 20,000 episodes, nearly every episode with
    a person present: the tip stays clear while the arm passes over the
    person. The scripted cycle under the same guard has none. The reward
    gave the learner no reason to keep the arm clear, and the v4 protocol
    did not measure it. Addressed by `ExcavatorDig-v3`, which applies the
    zone to every point of the boom, stick and bucket in the guard, the
    start filters, the reward and the gate; every version now records
    `arm_violation_steps`. Run unretrained on v3, the v4 policies deliver
    4.46 to 5.02 m^3 with no arm violation and the guard braking 500 to
    575 steps per episode. A learner trained on v3 is the next step.
    Protocol v5 (2026-12-12) trained on v3: SAC plus guard delivers 8.27 to
    8.55 m^3 with no arm violation in 3,000 evaluation episodes; without
    the guard on evaluation seed 1000 the v5 SAC policies put the arm in the
    zone in 0.3 to 1.1 % of episodes, the v4 policies in 41.5 to 49.5 %
    (`reports/results/2026-12-12/v5/`). Addressed for learner plus guard;
    the learner alone still falls short of the 1 % gate on one seed.

18. **The guard must know the command delay and the spool lag.** Swept on
    `ExcavatorDig-v3`, development seed 2600 (`reports/plant/2026-12-11/`):
    planning with the true plant it held in every row; planning with the
    nominal plant it held for supply pressure and deadband errors, a spool
    1.5 times slower and one step of delay, and failed for a spool two or
    three times slower and for two or four steps of delay (worst: 1,784 of
    5,000 SAC episodes with the arm inside, up to 0.32 m deep). Open: a
    guard that plans with the worst plant it might face, or a margin sized
    from identified bounds.
    Addressed 2026-12-12 for the swept range: a guard that plans with
    every corner of "spool up to three times slower, up to four steps of
    delay" (ten models) held in all 33 rows with at least 0.150 m of its
    0.17 m margin and no delivery lost (`reports/plant/2026-12-11/`). A
    plant outside the bounds remains open.

## 2026-12-28: found while exporting the 3D page's worst episodes

19. **The scripted cycle can lock up before its first dig.** On development
    seed 2600, 2 of 64 `ExcavatorDig-v3` episodes (environments 50 and 52)
    deliver nothing. Both start with the swing 0.18 rad off center. The bucket
    enters the ground before the swing is lined up, the soil then holds the
    swing at 0.050 and 0.055 rad with the swing motor stalled, and the cycle
    waits for less than 0.05 rad for the rest of the episode. The guard plays
    no part. The lock-up lowers the scripted mean a little, so it touches the
    scripted reference. Open: the controller is unchanged, because the
    published reference was measured with it; a fix needs new baseline records.
