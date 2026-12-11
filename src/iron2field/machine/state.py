"""Machine state: everything that evolves, so dynamics can be pure.

A controller that plans (sampling MPC) clones the state and rolls candidate
commands forward; system identification replays logs through a model from a
recorded state. Neither works if a model keeps state of its own, so every
evolving quantity, including the command delay line, lives here.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch


@dataclass
class MachineState:
    """Batched machine state; every field has leading dimension ``n``.

    ``q`` boom, stick and bucket angles (rad); ``swing`` (rad); ``qdot`` and
    ``swing_rate`` their rates; ``spool`` valve openings for boom, stick,
    bucket and swing; ``fill`` bucket contents (m^3); ``tip_velocity`` tip
    velocity (radial, height, tangential) in m/s from the last step;
    ``pressure_fraction`` load over relief pressure per function from the last
    step; ``command_queue`` the last ``max_latency_steps + 1`` commands, oldest
    first.
    """

    q: torch.Tensor
    swing: torch.Tensor
    qdot: torch.Tensor
    swing_rate: torch.Tensor
    spool: torch.Tensor
    fill: torch.Tensor
    tip_velocity: torch.Tensor
    pressure_fraction: torch.Tensor
    command_queue: torch.Tensor

    @classmethod
    def zeros(cls, n: int, max_latency_steps: int = 0,
              device: torch.device | str = "cpu") -> MachineState:
        """Return a batch of machines at rest with all angles zero."""
        return cls(
            q=torch.zeros(n, 3, device=device),
            swing=torch.zeros(n, device=device),
            qdot=torch.zeros(n, 3, device=device),
            swing_rate=torch.zeros(n, device=device),
            spool=torch.zeros(n, 4, device=device),
            fill=torch.zeros(n, device=device),
            tip_velocity=torch.zeros(n, 3, device=device),
            pressure_fraction=torch.zeros(n, 4, device=device),
            command_queue=torch.zeros(n, max_latency_steps + 1, 4, device=device),
        )

    def clone(self) -> MachineState:
        """Deep copy, so a planner can roll forward without touching the original."""
        return MachineState(**{f.name: getattr(self, f.name).clone()
                               for f in dataclasses.fields(self)})

    def repeat(self, times: int) -> MachineState:
        """Repeat each machine ``times`` times along the batch (for sampling)."""
        return MachineState(**{f.name: getattr(self, f.name).repeat_interleave(times, dim=0)
                               for f in dataclasses.fields(self)})

    def assign(self, idx: torch.Tensor, other: MachineState) -> None:
        """Overwrite rows ``idx`` with the rows of ``other`` (same length as idx)."""
        for f in dataclasses.fields(self):
            getattr(self, f.name)[idx] = getattr(other, f.name)
