# iron2field

**A policy that scores well in simulation has not moved any dirt yet.** iron2field trains learned control for heavy equipment (excavators first) and asks of every result: how much of the score survives a plant the policy was not trained on, and why the rest was lost.

There is no real machine here. The stand-in is a held-out simulated plant with dynamics the training model cannot represent, so every transfer result in this repository is sim-to-sim and says so. It applies the method of [Bench2Field](https://github.com/obiedeh/bench2field), budgets written before the run and the gap measured rather than assumed, to learned control for large hydraulic machines.

An EmbodiedEdge project. Apache-2.0.

> **Status, 2026-12-10: scaffold only.** No task, policy or result exists yet. A section is added here when its first measured result lands. What is not established is listed in [NOT_CLAIMED.md](NOT_CLAIMED.md).

## The four questions

Every result in this repository answers them, from committed records only.

1. **What ran, and on what.** Simulator, versions, policy and training recipe, board. Pending.
2. **How the pipeline works.** Task, observations, actions, reward terms, training and scoring. Pending.
3. **Issues found and their causes.** Every error is kept in [docs/ISSUES.md](docs/ISSUES.md), never cleaned up.
4. **Each optimization with its measured before and after.** Pending.

## Method

- Pass and fail bars are written before the run, never fitted to it.
- Three training seeds before a recipe is called better; comparisons are paired on the same seeded scenarios, with the test named.
- A simulation number is never reported as a field number. Where a sim-to-real gap is measured, both numbers and the gap are shown.
- Weights, checkpoints and videos stay out of git; records cite them by SHA-256 and size.

## Layout

```text
src/iron2field/   Package (empty until the first measured module)
tests/            Pytest suite, runs on a CPU-only machine
docs/             Decision log and issues log
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Change log

See [CHANGELOG.md](CHANGELOG.md).
