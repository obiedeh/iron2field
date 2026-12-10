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
