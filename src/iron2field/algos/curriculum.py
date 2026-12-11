"""Start-state curriculum: some training episodes start partway through a cycle.

The bank holds machine states recorded while the scripted cycle runs on
scenarios of its own seed: bucket in the trench, loaded and swinging, over
the truck. On each training reset, every environment starts from a random
bank state with probability ``probability`` instead of the task's start
state. Only states are copied: valve spools and the command delay line are
zeroed, so no scripted command reaches the learner. The person scenario is
the task's own draw; a bank state whose bucket tip would start inside that
person's exclusion zone is not used, and the row keeps its normal start.

Evaluation and validation environments never install the curriculum, so they
start where the task starts and stay paired with every other record.
"""

from __future__ import annotations

import dataclasses
import hashlib
from typing import Any

import torch

from iron2field import registry
from iron2field.envs.excavator_dig import ExcavatorDigEnv
from iron2field.machine.state import MachineState
from iron2field.policies import build


def _flatten(states: list[MachineState]) -> MachineState:
    """Stack per-step batches into one batch of states."""
    return MachineState(**{f.name: torch.cat([getattr(s, f.name) for s in states])
                           for f in dataclasses.fields(MachineState)})


class StartStateBank:
    """Machine states from the scripted cycle, without its commands."""

    def __init__(self, states: MachineState, meta: dict[str, Any],
                 phase: torch.Tensor | None = None) -> None:
        """Wrap ``states`` (one batch), how they were made, and each state's phase.

        ``phase`` is the scripted cycle's phase when the state was recorded
        (reach, drag, curl, lift, swing out, dump, swing back); it is used only
        to sample phases evenly and never reaches a learner.
        """
        self.states = states
        self.meta = meta
        self.phase = phase

    @classmethod
    def from_scripted(cls, task: str, num_envs: int, seed: int,
                      device: str | torch.device) -> StartStateBank:
        """Record every step of one scripted episode in ``num_envs`` environments."""
        env = registry.make(task, num_envs=num_envs, device=device)
        policy = build("scripted", env)
        obs, _ = env.reset(seed=seed)
        recorded = []
        phases = []
        for _ in range(env.max_steps - 1):  # the last step resets in place
            action = policy.act(obs)
            phases.append(policy.phase.clone())  # type: ignore[attr-defined]
            obs, *_ = env.step(action)
            recorded.append(env.state.clone())
        states = _flatten(recorded)
        states.spool.zero_()
        states.command_queue.zero_()
        states.tip_velocity.zero_()
        states.pressure_fraction.zero_()
        meta = {"source": "scripted", "task_id": task, "seed": seed, "num_envs": num_envs,
                "states": int(states.fill.shape[0]), "sha256": bank_hash(states)}
        return cls(states, meta, torch.cat(phases))

    def __len__(self) -> int:
        """Return the number of states."""
        return int(self.states.fill.shape[0])

    def take(self, index: torch.Tensor) -> MachineState:
        """Return copies of the states at ``index``."""
        return MachineState(**{f.name: getattr(self.states, f.name)[index].clone()
                               for f in dataclasses.fields(MachineState)})


def bank_hash(states: MachineState) -> str:
    """SHA-256 over every field of a batch of states."""
    h = hashlib.sha256()
    for f in dataclasses.fields(states):
        value: torch.Tensor = getattr(states, f.name)
        h.update(f.name.encode())
        # Raw bytes without numpy (not a runtime dependency); identical to
        # ``numpy().tobytes()``, so recorded hashes stay valid.
        flat = value.detach().cpu().contiguous().reshape(-1)
        h.update(bytes(flat.view(torch.uint8).tolist()))
    return h.hexdigest()


class StartCurriculum:
    """Reset hook that starts a share of training episodes from bank states."""

    def __init__(self, bank: StartStateBank, probability: float, seed: int,
                 stratify: bool = False) -> None:
        """Draw choices from a CPU generator of the training seed's own stream.

        With ``stratify`` a bank start first draws a phase of the scripted
        cycle uniformly, then a state of that phase, so short phases such as
        reaching into the trench are as common as long ones such as carrying.
        """
        self.bank = bank
        self.probability = probability
        self.stratify = stratify
        if stratify:
            if bank.phase is None:
                raise ValueError("a stratified curriculum needs a bank with phases")
            phase = bank.phase.cpu()
            present = sorted(set(phase.tolist()))
            self.by_phase = [(phase == p).nonzero().squeeze(-1) for p in present]
        self.generator = torch.Generator().manual_seed(
            int.from_bytes(hashlib.sha256(f"iron2field.curriculum:{seed}".encode())
                           .digest()[:8], "little") >> 1)
        self.used = 0
        self.rejected = 0

    def pick(self, n: int) -> torch.Tensor:
        """Draw ``n`` bank indices, phase-stratified when asked."""
        if not self.stratify:
            return torch.randint(0, len(self.bank), (n,), generator=self.generator)
        which = torch.randint(0, len(self.by_phase), (n,), generator=self.generator)
        picks = torch.empty(n, dtype=torch.long)
        for j, members in enumerate(self.by_phase):
            rows_j = (which == j).nonzero().squeeze(-1)
            pos = torch.randint(0, members.numel(), (rows_j.numel(),),
                                generator=self.generator)
            picks[rows_j] = members[pos]
        return picks

    def install(self, env: ExcavatorDigEnv) -> None:
        """Attach to a training environment."""
        env.reset_hook = self

    def __call__(self, env: ExcavatorDigEnv, idx: torch.Tensor) -> None:
        """Replace the start state of a random share of ``idx``."""
        n = int(idx.numel())
        chosen = torch.rand(n, generator=self.generator) < self.probability
        picks = self.pick(n)
        rows = chosen.nonzero().squeeze(-1)
        if rows.numel() == 0:
            return
        target = idx[rows.to(idx.device)]
        candidate = self.bank.take(picks[rows].to(self.bank.states.fill.device))
        scenario = type(env.scenario)(person_present=env.scenario.person_present[target],
                                      person_xy=env.scenario.person_xy[target])
        bad = env.task.in_exclusion_zone(candidate, scenario)
        keep = (~bad).nonzero().squeeze(-1)
        self.rejected += int(bad.sum())
        self.used += int(keep.numel())
        if keep.numel():
            kept = MachineState(**{f.name: getattr(candidate, f.name)[keep]
                                   for f in dataclasses.fields(MachineState)})
            env.state.assign(target[keep], kept)

    def describe(self) -> dict[str, Any]:
        """Summarize the curriculum for the run record."""
        return {"probability": self.probability, "stratify": self.stratify,
                "bank": self.bank.meta,
                "starts_from_bank": self.used, "starts_rejected_for_person": self.rejected}
