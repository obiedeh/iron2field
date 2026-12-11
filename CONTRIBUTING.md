# Contributing

Thanks for looking. iron2field reports numbers people may use to judge control methods for heavy machines, so changes follow a few strict rules. [AGENTS.md](AGENTS.md) is the short version; [docs/architecture.md](docs/architecture.md) is the design of record.

## Set up

```bash
git clone https://github.com/obiedeh/iron2field
cd iron2field
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU is the tested path
pip install -e ".[dev]"
pre-commit install
```

## Before opening a pull request

```bash
ruff check src tests
mypy
pytest
```

All three run in CI and must pass.

## Rules for changes

- **Respect the layers.** Physics primitives know nothing of tasks; machine models never compute rewards; tasks never integrate physics; controllers read observations only. If a change needs to cross a layer, change the contract in `docs/architecture.md` in the same pull request.
- **Version the task.** A change to dynamics, observations or reward registers a new task id (`ExcavatorDig-v1`) instead of changing `-v0`. A refactor that keeps the id must reproduce existing rollouts exactly.
- **Numbers come from run records.** A result in the README, docs or a commit message must come from a committed record written by `iron2field rollout` or a training script, on a named board. Until then it says "pending".
- **Bars before runs.** A study commits its pass and fail criteria, seeds and statistical test before its first training run.
- **Keep the issues.** Bugs found, their causes and fixes go into [docs/ISSUES.md](docs/ISSUES.md) and stay there.
- **Update [NOT_CLAIMED.md](NOT_CLAIMED.md)** when a result changes what is or is not established.
- **One concern per commit**, imperative subject under 72 characters, with a dated line in [CHANGELOG.md](CHANGELOG.md).
- **No weights, checkpoints, videos or logs in git.** Cite them by SHA-256 and size.
- **Physics needs a source or a test.** A new model term cites where its form comes from and has an analytic test.

## Reporting bugs

Open an issue with the task id, the config hash from the run record, the seed and the smallest script that shows the problem.
