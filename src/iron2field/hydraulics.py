"""Valve-controlled hydraulic actuators, batched over environments.

The model is the quasi-static valve and load relation for a critically centred
spool valve driving a cylinder (Merritt, *Hydraulic Control Systems*, 1967,
chapter 5): load flow through the metering orifice is

    Q = Kv * x * sqrt(max(Ps - sign(x) * P_L, 0))

with spool opening ``x`` in [-1, 1], supply (relief) pressure ``Ps`` and load
pressure ``P_L`` (positive when the load opposes extension). Cylinder speed is
the flow divided by the working area of the side being filled: the cap side
when extending, the rod side when retracting. Pump flow caps ``|Q|``.

Added on top of the orifice relation, each named so it can be measured on and
off later:

* spool dynamics: a first-order lag with time constant ``tau`` toward the
  commanded opening;
* a command deadband, rescaled so a full command still opens the valve fully;
* stall at relief: when the opposing load pressure reaches ``Ps`` no flow
  enters and the cylinder holds.

Left out on purpose (the held-out plant adds some of them later): actuator
inertia, oil compressibility, leakage, seal friction and line losses. Without
inertia the cylinder speed follows the flow at once, which is the usual
simplification for valve-controlled heavy machinery at control rates near
20 Hz.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CylinderParams:
    """One hydraulic function. Areas in m^2, pressures in Pa, speeds in m/s.

    ``no_load_speed`` is the extension speed at full spool opening with zero
    load; the valve gain ``Kv`` is derived from it so that parameter sets stay
    readable.
    """

    cap_area: float
    rod_area: float
    supply_pressure: float = 30e6
    no_load_speed: float = 0.3
    max_flow: float = 0.01
    deadband: float = 0.05
    tau: float = 0.08

    @property
    def valve_gain(self) -> float:
        """Kv such that full opening at zero load gives ``no_load_speed``."""
        return self.no_load_speed * self.cap_area / self.supply_pressure**0.5


def apply_deadband(command: torch.Tensor, deadband: torch.Tensor) -> torch.Tensor:
    """Zero commands inside the deadband and rescale the rest back to [-1, 1]."""
    command = command.clamp(-1.0, 1.0)
    magnitude = ((command.abs() - deadband) / (1.0 - deadband)).clamp(min=0.0)
    return torch.sign(command) * magnitude


def spool_step(spool: torch.Tensor, target: torch.Tensor, tau: torch.Tensor,
               dt: float) -> torch.Tensor:
    """Advance the first-order spool lag by ``dt`` with the exact discrete update."""
    alpha = 1.0 - torch.exp(-dt / tau)
    return spool + alpha * (target - spool)


def cylinder_velocity(spool: torch.Tensor, load_force: torch.Tensor,
                      cap_area: torch.Tensor, rod_area: torch.Tensor,
                      valve_gain: torch.Tensor, supply_pressure: torch.Tensor,
                      max_flow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (velocity, opposing pressure fraction) for each cylinder.

    ``load_force`` is positive when it opposes extension. The pressure fraction
    is the load pressure on the side being driven, divided by the supply
    pressure, and reaches 1.0 at stall; it feeds the machine-health term.
    """
    extending = spool >= 0
    area = torch.where(extending, cap_area, rod_area)
    load_pressure = load_force / area
    direction = torch.where(extending, torch.ones_like(spool), -torch.ones_like(spool))
    opposing = direction * load_pressure
    head = (supply_pressure - opposing).clamp(min=0.0)
    flow = valve_gain * spool * torch.sqrt(head)
    flow = flow.clamp(-max_flow, max_flow)
    velocity = flow / area
    pressure_fraction = (opposing / supply_pressure).clamp(min=0.0)
    return velocity, pressure_fraction
