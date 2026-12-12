# Rendering replays

Footage of the excavator comes from recorded simulator steps, not animation. Three steps take an episode to video:

```bash
# 1. Record every control step of one episode per environment (iron2field env).
iron2field replay --task ExcavatorDig-v3 \
  --checkpoint /mnt/backup/iron2field/checkpoints_v5/ExcavatorDig-v3_sac_t6.pt \
  --num-envs 64 --seed 2600 --out replay.pt

# 2. Turn one episode into world-frame poses (JSON).
iron2field scene --replay replay.pt --env 15 --out scene.json

# 3. Render in Isaac Sim (its own Python) and encode.
~/.venv/isaacsim5/bin/python tools/render/render_isaac.py \
  --scene scene.json --out frames/ --start 960 --steps 200
tools/render/encode.sh frames/ clip.mp4
```

- **The arm is where the simulated arm was.** `iron2field scene` computes the joint positions with the environment's own kinematics. `tests/test_replay.py` checks that the link lengths, the boom pivot and the swing plane match the task's geometry, and that the clearance matches the replay.
- **Replays refuse the protocol evaluation seed (1000)** unless `--allow-evaluation-seed` is passed. Footage uses development seeds.
- **The machine is a stand-in built from boxes** at the simulator's link lengths (boom 5.7 m, stick 2.9 m, bucket 1.5 m; boom pivot 0.5 m out and 2.0 m up). The person is a capsule.
- **The exclusion zone is a ring on the ground.** It is green, turns amber when any part of the arm is within `--warn` metres (default 0.5) of the zone, and red on steps where the guard braked.
- **Cameras:** `--camera three_quarter|operator|top`.
- **Frames:** one per 0.05 s control step. `encode.sh` blends them to 30 fps.
- **Output:** replays, scenes, frames and clips are large and go under `/mnt/backup/iron2field/render/`, never into the repository.
- **A licensed machine model** replaces the stand-in when it is rigged to the same four joints; nothing upstream of the renderer changes.
