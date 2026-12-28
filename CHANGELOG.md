# Changelog

## 2026-12-28

- The 3D replay page's episodes meet the owner's simulation replay standard.
  Each file now holds body poses, joint angles, timed events (guard braking,
  dumping, spilling), the scene, the units, the episode totals, and lists of
  what is recorded and what is drawn. The exporter refuses a recording that
  lacks its provenance, and `tools/render/check_replay.py` runs in CI on every
  episode and on a short new one. The page shows the public, typical and worst
  episode of each controller; `scripted-ep8` gives way to the typical one.
  Motion and totals of environment 15 are unchanged. Both recordings were made
  on `rtx-5090-workstation` from a clean tree at `8522d72`, replace the two
  named below as the page's source, and are kept outside git:
  - trained policy: `ExcavatorDig-v3_sac-ExcavatorDig-v3_sac_t6_s2600_20261228T131955Z`,
    7,003,299 bytes, SHA-256
    `ab9ffcff49d95d739e3de3763c76acd4d5f3d6a5d684b09c7b0cd43bbce95a37`
  - scripted: `ExcavatorDig-v3_scripted_s2600_20261228T132001Z`, 7,004,921
    bytes, SHA-256
    `3e9d6ee8e764bcda1711ddbac2826d3f126163d026fea6bb97debdcac237e35b`
- `docs/ISSUES.md` item 19: the scripted cycle locks up before its first dig in
  2 of 64 episodes.
- `iron2field replay` writes files that explain themselves: run id, simulator
  and version, the trained policy's checkpoint hash (none for a scripted run),
  units and axes, joint names and signs with the hash of the kinematics source,
  and lists of what is recorded and what is not simulated. It also keeps joint
  rates, load pressure and truck contacts at every step. The rule for which
  episodes the 3D page shows is in `docs/DECISIONS.md`.
- The 3D replay page opens with the trained policy (SAC with guard, development
  seed 2600, environment 15), recorded again from a clean tree at `1696d3a`:
  8 guard-braked steps of 1,200 and a smallest clearance of 0.177 m, the same
  as the published figure. Source replay `v5_sac_t6_s2600_1696d3a.pt`, SHA-256
  `595d9e7892baf0771918338aa686e2fc50bcec01aaf5aeb09ecc46f4977f3693`,
  4,467,667 bytes, kept outside git. The project page links to the replay.
- The two scripted episodes are recorded again on `rtx-5090-workstation` from a
  clean tree, since their first source file was not kept. Motion and totals are
  unchanged. Source replay `v3_scripted_s2600_be7e41f.pt`, SHA-256
  `1b8ea45d41d256b8a2d8de74bc070e7334bf66baceb17e32ce7fb498419a0a14`,
  4,465,907 bytes, kept outside git.

## 2026-12-24

- Interactive 3D replay page (`site/replay3d/`): recorded episodes played back
  in the browser with camera, speed and episode controls, bucket load,
  delivered volume, clearance to the zone and guard state. It opens with two
  scripted-controller episodes on development seed 2600 (environments 8 and
  15). Machine, truck, worker and soil are drawn; the arm is placed on the
  recorded joints. `tools/render/export_web.py` writes an episode for the page
  from an `iron2field replay` file, checks it against the episode totals and
  link lengths, and carries the run's provenance and the file's SHA-256.

## 2026-12-15

- Link-preview image (`site/images/og-iron2field.jpg`, 1200x630) is now the
  project page hero as rendered: the replay still with the page's label,
  title, summary and author over the scrim, without the top bar, buttons or
  caption. The image alt text now describes the title over the still.
- The link-preview image is served under a new name,
  `site/images/og-iron2field-hero.jpg`, because link-preview services keep
  the previous picture for an unchanged image address.

## 2026-12-14

- Project page redesign in the owner's site theme: dark by default with a
  light toggle and light print, a full-bleed replay still as the hero, a
  sticky section nav with the active section marked, and five replay stills
  of the showcase episode (`site/images/`, JPEG and WebP, under 170 KB each)
  numbered on the same timeline as figure 4. `make_figures.py` now writes
  each figure in light and dark, wide and phone-width (text 13 units or
  more) static-colour variants and adds the still times to `numbers.json`.
  OpenGraph and Twitter card image and tags for link previews. The README
  shows the hero still, the page link and the results, learning-curve and
  clearance figures.
- Citation title drops "measured by transfer" until a transfer result exists.

- Project page in `site/`: abstract, method diagram, protocol v5 learning
  curves and results, one guarded episode, the plant robustness sweep,
  limitations and how to reproduce. `tools/site/make_figures.py` builds its
  four figures and `site/data/numbers.json` from the run records and checks
  them against `compare.md`; `.github/workflows/pages.yml` deploys `site/`
  once Pages is switched on.
- Renders can look like a real site: HDR sky with a high sun and a soft
  fill light (`--sky`), trees on dry grassland (`--nature`), path tracing
  (`--path-trace`, `--spp`), an eye-level camera, sloped pit walls, a spoil
  heap, a painted zone band instead of a glowing disc, and higher-contrast
  dirt textures. The sun shines from behind and beside the camera with a
  weak fill, the pit is darker earth with a moist floor, and both machines
  carry dust and dried-mud grime (`rig_asset.py`, `prep_truck.py`).

## 2026-12-13

- Render tooling drives a licensed excavator model: `tools/render/rig_asset.py`
  splits it into links and cylinders from a rig map kept beside the asset,
  `render_isaac.py --machine` stretches each link onto the simulator's pins,
  and `--at` renders stills. Ground, pit and soil are textured; the bucket
  heap, falling grains and truck pile follow the recorded fill, delivery and
  spill values (drawn, not simulated).
- Renders take a skinned character for the person (`--person-asset`,
  `--person-anim`), and falling soil is finer and mixed (dark and light
  grains, clods, stones) with dust where it lands.
- Renders place a licensed truck (`--truck-asset`) with its bed as wide as
  the task's bed; `tools/render/prep_truck.py` links the textures the
  converter dropped, weathers the paint, makes the glass transparent and
  repairs wheel references. Dust is fine motes instead of translucent puffs,
  and the zone ring glows less onto nearby parts.

## 2026-12-12

- `iron2field scene` writes one replayed episode as world-frame joint
  positions (JSON) computed with the environment's kinematics, and
  `tools/render/` renders it in Isaac Sim with a stand-in machine at the
  simulator's dimensions, the person and the exclusion zone (green, amber
  near the arm, red when the guard brakes). A test checks link lengths,
  pivot, swing plane and clearance against the task.
- `iron2field replay` records every control step of one episode per
  environment (joint angles, swing, fill, per-link clearance, the guarded
  command, guard braking, delivery, spill, violations) for rendering, from a
  scripted policy or a checkpoint, with `--plant` options. It refuses the
  protocol evaluation seed unless told otherwise. A test checks its totals
  against the run's own episode totals.
- Protocol v5 outcome recorded (`reports/results/2026-12-12/v5/`, README,
  v5 document): SAC plus whole-arm guard beats the scripted reference on all
  three seeds (8.45, 8.55, 8.27 m^3 per episode, no arm violation episode in
  3,000); PPO does not (8.06, 3.94, 0). Unguarded, the SAC policies keep the
  arm clear in 98.9 to 99.7 % of episodes.
- Protocol v5 pilot recorded (`reports/pilot/2026-12-12/v5/`): SAC learns on
  both pilot seeds on the whole-arm task (8.49 and 8.20 m^3 per episode on
  validation, no arm violation episode), PPO on neither.
- Worst-case guard sweep recorded (`reports/plant/2026-12-11/`, issue 18,
  NOT_CLAIMED): planning with ten bounding models it held in all 33 rows,
  kept at least 0.150 m of its 0.17 m margin and lost no delivery.
- A guard with several machine models looks ahead with all of them in one
  batched rollout instead of one after another; its decisions are unchanged
  (tested against the one-at-a-time result).
- Protocol v5 (`docs/experiments/ppo_vs_sac_v5.md`), written before its
  runs: PPO against SAC on `ExcavatorDig-v3`, the whole-arm zone, fresh
  seeds, with an unguarded secondary measurement.

## 2026-12-11

- Corner models take every whole delay step from 0 to the bound, not only the
  ends (a guard planning for 0 and 4 steps kept 6 mm at 1 step).
- The guard can plan with several machine models and accept a command only
  if it is safe under all of them (`safety.guard.corner_models`);
  `--guard-model robust` with `--guard-bound FIELD=VALUE` (default: a spool
  three times slower and four steps of delay) uses every corner of the
  bounds.
- Plant-perturbation sweep of the v3 guard (`reports/plant/2026-12-11/`,
  issue 18): it holds in every row when it plans with the true plant; with
  the nominal plant it holds for pressure, deadband, a 1.5 times slower
  spool and one step of delay, and fails for two or more steps of delay or a
  spool twice as slow.
- Every version records `min_arm_clearance`, the smallest whole-arm distance
  to the zone's edge over the episode (capped at 10 m, the value an episode
  without a person records).
- `rollout` and `evaluate` take `--plant FIELD=VALUE` (a factor on supply
  pressure, deadband, spool time constant or soil, or a command latency in
  steps) and `--guard-model plant|nominal`, to test the guard against a
  machine it does or does not know; the record carries a `plant` entry. The
  environment takes `guard_params` for the same purpose.
- Issue 17 and whole-arm evidence (`reports/arm/2026-12-11/`): the protocol
  v4 SAC policies keep the bucket tip clear but put the arm inside the zone
  in 40 to 50 % of development episodes; README, NOT_CLAIMED and the v4
  document say so.
- `ExcavatorDig-v3`: the exclusion zone covers the whole arm (boom, stick and
  bucket, sampled along each link with the sampling error added to the
  guard margin), in the guard, the start redraw, the start-bank filter, the
  reward and `violation_steps`. Every version now also records
  `arm_violation_steps`. `iron2field.safety.clearance` holds the test.
  Earlier versions' configurations and results are unchanged.
- Guard evidence on development seed 2600 recorded
  (`reports/guard/2026-12-11/`): random and scripted policies and the three
  protocol v4 SAC checkpoints have no violation episode in 20,000 each with
  the guard; the same checkpoints without it have 608, 85 and 174.
- `iron2field evaluate` takes `--task` to evaluate a checkpoint on another
  version of its task (for example without the guard) and `--out` to write a
  run record naming both tasks.
- Protocol v4 outcome recorded (`reports/results/2026-12-11/v4/`, v4
  document, README status, NOT_CLAIMED, issue 16): SAC plus guard beats the
  scripted reference on evaluation seed 1000 (8.73, 8.76 and 8.74 m^3 per
  episode against 2.907, no violation episode in 3,000) and ranks above PPO
  plus guard on every seed (p = 0.10); PPO plus guard 3.98, 3.84 and 0.00.
  Without the guard the v4 SAC checkpoints have 0.4 to 3.0 % violation
  episodes on a development seed; 42 of 1,000 seed-1000 scenarios have a
  redrawn person in v2.
- Protocol v4 pilot recorded (`reports/pilot/2026-12-11/v4/`): SAC learns on
  both pilot seeds (8.74 and 8.76 m^3 per episode on validation, no
  violation episode), PPO on neither, so seeds 3 to 5 run for both.
- Protocol v4 written before any run under it
  (`docs/experiments/ppo_vs_sac_v4.md`): PPO vs SAC on `ExcavatorDig-v2`,
  learner plus machine-side guard, v3's recipe and rules, fresh seeds
  (pilot 102 and 103, confirmatory 3 to 5), the bar unchanged at 2.907;
  guarded scripted reference on evaluation seed 1000 recorded (2.211 m^3,
  gate passes) as a second reference.
- The curriculum bank hash no longer needs numpy, which is not a runtime
  dependency (CI failed without it); the bytes hashed, and so every recorded
  bank hash, are unchanged.
- `ExcavatorDig-v2`: v1 plus a machine-side exclusion guard
  (`iron2field.safety`, `ExclusionGuard`, `GuardParams`): a command is sent
  only if one step of it followed by braking through the delay line and the
  spool lag keeps the bucket tip 0.1 m outside the zone, else the guard
  brakes. People drawn within 1 m of the start pose are redrawn. Episode
  results gain `guard_steps` (zero for v0 and v1; their config hashes are
  unchanged). On development seed 2600, 20,000 episodes each: random and
  scripted policies have no violation under the guard. Tests in
  `tests/test_guard.py`.
- Protocol v3 outcome recorded (`reports/results/2026-12-11/v3/`, v3
  document, README status, issue 16): SAC 8.39, 8.41 and 8.28 m^3 per
  episode on evaluation seed 1000, seed 0 failing the gate with 1.1 %
  violation episodes; PPO 0.00, 0.00 and 3.98. Neither beats the reference
  under the v3 rules.
- Protocol v3 pilot recorded (`reports/pilot/2026-12-11/v3/`): SAC learns
  on both pilot seeds (8.46 and 8.40 m^3 per episode on validation), PPO on
  neither (0.17 and 0.00), so seeds 0 to 2 run for both.
- Scripted reference on `ExcavatorDig-v1`, evaluation seed 1000, recorded
  with its gate (`reports/baselines/2026-12-11/`): 2.907 m^3 per episode,
  gate fails with 29.9 % of episodes entering the exclusion zone.
- Protocol v3 written before any run under it
  (`docs/experiments/ppo_vs_sac_v3.md`): action hold 5, phase-stratified
  curriculum, SAC at 16 updates per step, 400M steps, gate-filtered
  selection with a 0.5 % violation margin, `compare --rules v3`; findings of
  the exploratory phase on development seeds, issues 14 and 15, NOT_CLAIMED
  lines on cycle time and the reference's gate failure, decision log entry.
- `compare --rules v3`: "safer than the reference at comparable delivery"
  needs each run, not the mean over runs, to reach 90 % of the reference,
  so a seed that never learned cannot hide behind one that did. `v0` stays
  the default for protocols v0 to v2. `compare` refuses records evaluated on
  different tasks or seeds. `train --select-max-violation` keeps a margin
  under the gate's violation limit when choosing the checkpoint.
- Gate-filtered checkpoint selection (`select="gated_best"`, `train
  --select gated_best`): the kept checkpoint is the validation point with
  the most delivery among those whose validation episodes pass the full
  safety gate, else the final update; the record stores the rule and the
  chosen step. Validation points now record truck contacts and the gate.
  `train` gains `--start-bank-stratify`, `--val-seed` and `--eval-seed`.
  SAC step counting under action hold is tested.
- Action hold (`iron2field.algos.hold.ActionHold`, `action_hold` in PPO and
  SAC settings): the learner decides every `k` control steps, sees the
  discounted sum of the held steps' rewards and discounts by `gamma**k`, so
  the task and its shaping are unchanged. `DeterministicPolicy` repeats each
  decision `k` steps at evaluation. PPO's update count now divides by `k`
  (it trained `k` times the requested steps before).
- Start curriculum `stratify` option: a bank start draws a phase of the
  scripted cycle uniformly, then a state of that phase, so short phases are
  as common as long ones. Tests in `tests/test_hold.py`.

## 2026-12-10

- Protocol v2 pilot recorded (`reports/pilot/2026-12-10/v2/`): four 100M-step
  GPU runs, none delivered from the task's starts, so v2 stops before seeds
  0 to 2 (issue 13). `iron2field compare` applies the protocols' decision
  rules (gate, scripted reference, two-sided sweep test) to evaluation
  records and refuses pilot records.
- Protocol v2 written before any run under it: `ExcavatorDig-v1` with a
  training-only start-state curriculum (`iron2field.algos.curriculum`, half
  of training episodes start from scripted-cycle states with commands
  zeroed, starts inside the exclusion zone refused, shaping potential reset)
  and PPO squashed with tanh (`PPOSettings.squash`, issue 12). `train`
  gains `--start-bank-prob` and `--start-bank-seed`; records store the
  curriculum, the bank's SHA-256 and how many starts it replaced. Boolean
  settings parse from `--set`.
- PPO vs SAC pilot on `ExcavatorDig-v1` recorded
  (`reports/pilot/2026-12-10/ExcavatorDig-v1_*.json`): four 100M-step GPU
  runs, none delivered material, so protocol v1 stops before seeds 0 to 2
  (issue 11). README status, the four questions and NOT_CLAIMED updated.
- `ExcavatorDig-v1`: v0 plus a potential-based `shaping` term (fill, and
  closeness of a loaded bucket to the dump pose; weights 3.0 and 4.0 derived
  from the scripted reference record), with its own config type so v0's
  config hash is unchanged; the episode `return` stays the task reward.
  Tests pin the v0 hash against the committed baselines, the shaping sum
  over an episode, and v0 and v1 matching on delivery and safety. Protocol
  `ppo_vs_sac_v1` written before any v1 run.
- PPO vs SAC pilot recorded (`reports/pilot/2026-12-10/`): four 100M-step
  GPU runs, none delivered material, so the protocol stops before seeds 0 to
  2 (issue 10). Positive control: both learners improve on a dense-reward
  task in `tests/test_learners_learn.py`. README status, the four questions
  and NOT_CLAIMED updated.
- PPO and SAC learners (`iron2field.algos`) with the study's settings as
  defaults: done is `terminated | truncated` with no bootstrap across the
  in-place reset, SAC stores the final observation of a finished row,
  observation statistics are kept in the checkpoint and frozen at evaluation,
  replay stays on the GPU. `iron2field train` checkpoints the agent and
  writes a run record with the validation curve, the settings and their
  hash, the checkpoint hash and the safety gate; `iron2field evaluate`
  re-evaluates a checkpoint. `iron2field.evaluation.safety_gate` scores the
  three gate conditions and is now in every rollout record too. Training
  envs spread their episode phase once after reset (decision log). PPO vs
  SAC protocol approved with a declared pilot, defined before it ran;
  `train --eval-envs 0` trains without touching the evaluation scenarios.
- PPO vs SAC protocol proposed before any training
  (`docs/experiments/ppo_vs_sac_v0.md`): budget, seeds, fixed settings,
  safety gate and decision rules, with zero, random and scripted reference
  records on 1,000 evaluation scenarios (`reports/baselines/2026-12-10/`),
  and the scripted evaluation repeated on the GPU, matching the CPU record
  within its rounding. Two-sided p = 0.10 for the n = 3 comparison, and the
  winner must pass the safety gate. Random policy draws actions on the CPU,
  so a seed gives the same actions on every device. Issue 9 corrects
  unrecorded numbers in issues 7 and 8.
- Contracts before training: a seeded plant-noise stream passed to
  `Dynamics.step`, kept apart from the scenario stream; scenarios drawn on
  the CPU so a seed gives the same scenarios on every device (it did not
  before, found on the first GPU run); `info["final_obs"]` at the end of an
  episode; the time limit is terminal for learning (decision log); run
  records name the dynamics class and hash its `MachineParams`; `rollout`
  writes to `runs/` by default; a committed regression fixture checks `-v0`
  rollouts within float tolerance. CPU rollouts unchanged bit for bit.
  Issues 7 to 9.
- Wording matches what exists: README and package description no longer
  say the project trains or that the held-out plant exists; GPU marked
  untested; no release date before a release. Ruff pinned to one version in
  CI, dev extras and pre-commit.
- Project surface: README rewrite (quick start, architecture, status by
  layer, method), task specification for `ExcavatorDig-v0`, CONTRIBUTING,
  SECURITY, CITATION.cff, pull request template, pre-commit hooks, and CI
  split into lint, strict type check, tests with coverage on Python 3.10 and
  3.12, and package build.
- Architecture: split into `physics` (primitives), `machine` (design data,
  state, per-machine parameters, pure `Dynamics` contract, nominal model with
  a command delay line), `tasks` (scenarios, reward terms, observation
  layout), `envs` (batching and auto-reset) and `control` (scripted cycle on
  observations only). Controllers take `act(obs)`. Rollouts reproduce the
  previous version bit for bit. Design of record in `docs/architecture.md`;
  strict mypy passes.
- Tooling: ruff rule set (docstrings, imports, bugbear, pyupgrade), strict
  mypy configuration, package metadata, dev extras and dynamic version.
- Run records (`iron2field.run/1`: per-episode results, config hash, git
  commit and dirty flag, board label, no host names), reference policies
  (zero, random, scripted) and the `iron2field` command (`list`, `rollout`,
  `bench`).
- Task registry: `iron2field.make("ExcavatorDig-v0", num_envs)`, versioned
  ids that are never overwritten, typed package marker.
- Dig task fixes before any training: signed moment arms so crowd and curl
  extend their cylinders (cap side), fill only from motion into the bucket
  cavity, cutting resistance against the intended motion (no stall chatter),
  pressure fraction clamped for reward and observations; torch in CI.
- Excavator dig-and-load task: batched valve-controlled hydraulics, boom, stick
  and bucket kinematics with swing, earthmoving-equation soil resistance,
  four reward terms, scripted reference cycle, analytic physics tests and
  task tests. Not trained yet.
- Scaffold: README with scope and status, engineering rules, NOT_CLAIMED list,
  decision and issues logs, package stub, repository hygiene tests and CI.
  No task, policy or result yet.
