"""Per-machine parameters: the data that randomization and system ID change.

Each field is a tensor with leading dimension ``n``, so every machine in a
batch can differ. Changing these never requires changing dynamics code.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch

from iron2field.machine.spec import MachineSpec


@dataclass
class MachineParams:
    """Per-machine data, each a tensor with leading dimension ``n``.

    Supply pressure, deadband and spool time constant per function (n, 4);
    soil density and cohesion in the trench (n,); command latency in control
    steps (n,), at most ``MachineSpec.max_latency_steps``.
    """

    supply_pressure: torch.Tensor
    deadband: torch.Tensor
    tau: torch.Tensor
    soil_density: torch.Tensor
    soil_cohesion: torch.Tensor
    latency_steps: torch.Tensor

    @classmethod
    def nominal(cls, spec: MachineSpec, n: int,
                device: torch.device | str = "cpu") -> MachineParams:
        """Data-sheet values for ``n`` identical machines."""
        cyl = spec.cylinders

        def per_function(values: list[float]) -> torch.Tensor:
            """Repeat one value per function across the batch."""
            return torch.tensor(values, dtype=torch.float32, device=device).repeat(n, 1)

        return cls(
            supply_pressure=per_function([c.supply_pressure for c in cyl]),
            deadband=per_function([c.deadband for c in cyl]),
            tau=per_function([c.tau for c in cyl]),
            soil_density=torch.full((n,), spec.soil.density, device=device),
            soil_cohesion=torch.full((n,), spec.soil.cohesion, device=device),
            latency_steps=torch.zeros(n, dtype=torch.long, device=device),
        )

    def repeat(self, times: int) -> MachineParams:
        """Repeat each machine's parameters ``times`` times along the batch."""
        return MachineParams(**{f.name: getattr(self, f.name).repeat_interleave(times, dim=0)
                                for f in dataclasses.fields(self)})
