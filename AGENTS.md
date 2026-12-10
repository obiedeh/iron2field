# AGENTS.md

Engineering rules for anyone, human or automated, changing iron2field.

The repository hygiene rules for all of the owner's repositories are in the
[Repository hygiene policy](https://github.com/obiedeh/obiedeh-brand/blob/main/AGENTS.md#repository-hygiene-standing-every-repo)
and apply here in full. In short: board labels only (`jetson-agx-thor`,
`jetson-orin-nx`, `rtx-5090-workstation`), no host names, home-directory paths
or LAN addresses, no em dashes in prose, no tool names, no handoff notes or
plans in the tree, no history rewrites, and a dated change-log line in every
commit. `tests/test_repo_hygiene.py` enforces the prose rules in CI.

## Rules for this repository

1. **No fabricated numbers.** A result appears in the README, docs or a commit
   message only if it came from a committed run record. Until then it says
   "pending".
2. **Bars before runs.** Success criteria, seeds and the comparison test are
   written down before the first training run of a study.
3. **Simulation is labelled.** Every run record carries its lane
   (`simulation` or `physical`). A simulation result is never described as a
   machine result.
4. **Three seeds before a verdict.** A recipe is not called better on one
   training run; comparisons are paired on the same seeded scenarios.
5. **Keep the issues.** Every failure, its cause and its fix go into
   `docs/ISSUES.md` and stay there.
6. **What is not established is listed** in `NOT_CLAIMED.md` and updated with
   each result.
7. **Large files stay out of git.** Weights, checkpoints, logs and videos are
   cited by SHA-256 and size.
8. **One concern per commit**, imperative subject under 72 characters, with a
   dated line in `CHANGELOG.md`.

## Tests

Tests run on a CPU-only machine and skip what needs a simulator or a GPU.
Python 3.10 stays supported.
