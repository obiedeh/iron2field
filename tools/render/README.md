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
- **The machine is a stand-in built from boxes** at the simulator's link lengths (boom 5.7 m, stick 2.9 m, bucket 1.5 m; boom pivot 0.5 m out and 2.0 m up), unless `--machine rig.json` names a rigged licensed model (below). The person is a capsule.
- **The exclusion zone is a ring on the ground.** It is green, turns amber when any part of the arm is within `--warn` metres (default 0.5) of the zone, and red on steps where the guard braked.
- **Cameras:** `--camera three_quarter|operator|top`.
- **Frames:** one per 0.05 s control step. `encode.sh` blends them to 30 fps.
- **Output:** replays, scenes, frames and clips are large and go under `/mnt/backup/iron2field/render/`, never into the repository.
- **Licensed machine model.** `rig_asset.py rig_map.json` splits a model into tracks, house, boom, stick, bucket and hydraulic cylinders and writes `rig.json`. The rig map (the model's axes, its four pins and which meshes belong to which link) lives beside the asset under `/mnt/backup`, because the model is licensed and never enters the repository. Each link is stretched along its own axis so its pins land on the simulator's pins; cylinders are aimed and stretched between their mounts. The map can also weather the paint to muted, dusty tones.
- **Soil is drawn, not simulated.** The dirt ground and pit are procedural textures; the heap in the bucket follows the recorded fill, grains fall on recorded delivery and spill steps, and the pile in the truck grows with the delivered total. Grains are a mix of fine dark and light soil, clods and stones, with dust where they land. Videos say so in their description.
- **Truck:** `--truck-asset` places a licensed truck (Y up, cab towards +Z) scaled so the tipper body named by `--truck-bed` is as wide as the task's bed (soil the simulator counts as delivered lands inside it; the rim then sits a little above the task's 2.5 m truck height), bed centred on the task's truck radius. `prep_truck.py` readies a converted model first: it links the textures the converter left off, weathers the paint to dusty tones, makes the glass transparent, rebinds the wheels to the textured materials and repairs broken prop references.
- **Person:** `--person-asset` replaces the capsule with a skinned character at the recorded spot, facing the machine; `--person-anim` binds an idle animation. The NVIDIA Isaac Sim construction-worker character and idle animation are kept under `/mnt/backup/iron2field/assets/people/`, never in the repository.
- **Realistic look:** `--sky` lights the scene with an HDR sky plus a high sun and a soft shadowless fill so shaded parts keep detail; `--nature` scatters trees around the site on dry grassland (assets in centimetres are converted to metres); `--path-trace --spp 64` renders with path tracing and denoising; `--camera ground` is an eye-level view; `--warmup` gives heavy scenes time to load materials. The pit has sloped walls, and a spoil heap sits behind the machine. The NVIDIA sky and vegetation assets are kept under `/mnt/backup/iron2field/assets/nature/`, never in the repository.
- **Stills:** `--at 25,60,92` renders only those control steps, to check a rig before a full clip.

## Interactive page

`site/replay3d/` plays recorded episodes in the browser. Add one from a replay file:

```bash
python tools/render/export_web.py --replay replay.pt --env 15 \
  --name sac-guard-ep15 --label "Trained policy (SAC) with guard" --first
```

- **Which episodes.** `--env` names the public one; `--pick typical` and `--pick worst` choose by the rule in `docs/DECISIONS.md`.
- **What is recorded and what is drawn.** Every episode file lists both, under `recorded` and `not_simulated`. Poses, joint angles, fill, delivery, spill, clearance, guard braking and the worker's position are recorded. Machine, truck and worker bodies, cylinders, terrain and soil grains are drawn.
- **Checks.** `check_replay.py` tests a file against the owner's simulation replay standard: identity, provenance, units, one pose per step, events, scene and totals. It is a copy, so change the original first. The exporter runs it and also refuses wrong totals, link lengths or joint limits, and recordings made before the recorder wrote its provenance. Swing has no limit, so limits are tested for the three arm joints.
- **Size.** About 330 kB of JSON for 1,200 steps, with the source file's SHA-256. The recording stays under `/mnt/backup/iron2field/replays/<run id>/`.
- **No licensed models.** Everything on the page is built from code.
