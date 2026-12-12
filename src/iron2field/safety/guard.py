"""A machine-side guard that keeps the machine out of the person's exclusion zone.

The guard sits where a production machine's boundary limiting sits: in the
machine controller, between whatever commands the machine (an operator, a
scripted cycle or a learned policy) and the valves. It does not learn and
does not read the commanding policy; it reads the machine state, the
person's position and the machine model.

Rule, at every control step: accept the incoming command only if the
machine, after one step under that command followed by braking (zero
command) for the length of the command delay line plus ``brake_steps``,
keeps its bucket tip at least ``margin`` beyond the exclusion radius at
every step. Otherwise send the brake instead.

Why this holds: an accepted command was checked as "the commands already
queued, then braking". Braking at the next step therefore follows a path
that was already checked, so by induction the tip never enters the zone as
long as the machine starts outside it, the model the guard uses is the model
that moves the machine, and braking brings the machine to rest within the
look-ahead. The task version that uses the guard never starts a tip inside
the zone. With a different plant (randomized parameters, a learned model)
the guarantee becomes a margin, and its size must be shown for that plant.

Only machines whose tip is within ``screen`` metres of the zone's edge are
checked, so the look-ahead costs little when the person is far away.

``body`` chooses what is kept out: ``"tip"`` (the bucket tip, as in
``ExcavatorDig-v2``) or ``"arm"`` (every point of the boom, stick and bucket,
as in ``ExcavatorDig-v3``). For the arm, clearance is sampled along each
link and the margin is raised by the sampling error, so the guarantee holds
for the whole link, not only its samples.

``filter`` takes one machine model or several. With several, a command is
accepted only if the look-ahead keeps the margin under every one of them:
a guard for a machine whose delay or valve response is known only within
bounds plans with the bounding models (``corner_models``).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

import torch

from iron2field.machine.dynamics import Dynamics, tip_world
from iron2field.machine.params import MachineParams
from iron2field.machine.state import MachineState
from iron2field.safety.clearance import arm_clearance, sample_error
from iron2field.tasks.dig import DigTaskParams, Scenario

BODIES = ("tip", "arm")


@dataclass(frozen=True)
class GuardParams:
    """Guard settings; part of the configuration hash of a guarded task."""

    margin: float = 0.1
    brake_steps: int = 8
    screen: float = 4.0


def take(batch: Any, rows: torch.Tensor) -> Any:
    """Rows of a dataclass whose fields all have the batch as leading dimension."""
    return type(batch)(**{f.name: getattr(batch, f.name)[rows]
                          for f in dataclasses.fields(batch)})


def concat(batches: Sequence[Any]) -> Any:
    """Stack dataclasses of the same type along their batch dimension."""
    first = batches[0]
    return type(first)(**{f.name: torch.cat([getattr(b, f.name) for b in batches])
                          for f in dataclasses.fields(first)})


class ExclusionGuard:
    """Filter commands so the bucket tip stays outside the exclusion zone."""

    def __init__(self, params: GuardParams, task: DigTaskParams, dynamics: Dynamics,
                 dt: float, body: str = "tip") -> None:
        """Use ``dynamics``, the model that moves the machine, for the look-ahead."""
        if body not in BODIES:
            raise ValueError(f"body must be one of {BODIES}, got {body!r}")
        self.params, self.task, self.dynamics, self.dt = params, task, dynamics, dt
        self.body = body
        self.horizon = dynamics.spec.max_latency_steps + params.brake_steps
        self.margin = params.margin + (sample_error(dynamics.spec) if body == "arm" else 0.0)

    def clearance(self, state: MachineState, scenario: Scenario) -> torch.Tensor:
        """Distance from the guarded body to the zone's edge (m); +inf with no person."""
        if self.body == "arm":
            return arm_clearance(state.q, state.swing, scenario, self.dynamics.spec,
                                 self.task)
        _, height, xy = tip_world(state.q, state.swing, self.dynamics.spec)
        gap = (xy - scenario.person_xy).norm(dim=-1)
        vertical = (height - self.task.person_height).clamp(min=0.0)
        distance = torch.sqrt(gap**2 + vertical**2) - self.task.exclusion_radius
        return torch.where(scenario.person_present, distance,
                           torch.full_like(distance, float("inf")))

    def check(self, state: MachineState, command: torch.Tensor, params: MachineParams,
              scenario: Scenario) -> torch.Tensor:
        """Whether one step of ``command`` then braking keeps the margin (per row)."""
        brake = torch.zeros_like(command)
        state, _ = self.dynamics.step(state, command, params, self.dt)
        worst = self.clearance(state, scenario)
        for _ in range(self.horizon):
            state, _ = self.dynamics.step(state, brake, params, self.dt)
            worst = torch.minimum(worst, self.clearance(state, scenario))
        return worst >= self.margin

    def filter(self, state: MachineState, command: torch.Tensor,
               params: MachineParams | Sequence[MachineParams],
               scenario: Scenario) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the command to send and, per row, whether the guard braked.

        ``params`` is the machine the guard plans with, or several; with
        several, the command must be safe under every one.
        """
        models = [params] if isinstance(params, MachineParams) else list(params)
        braked = torch.zeros(command.shape[0], dtype=torch.bool, device=command.device)
        near = (self.clearance(state, scenario) < self.params.screen).nonzero().squeeze(-1)
        if near.numel() == 0:
            return command, braked
        rows_state, rows_command = take(state, near), command[near]
        rows_scenario = take(scenario, near)
        if len(models) == 1:
            safe = self.check(rows_state, rows_command, take(models[0], near), rows_scenario)
        else:
            # One look-ahead over every model at once: the rows repeated per model.
            m = len(models)
            safe = self.check(concat([rows_state] * m), rows_command.repeat(m, 1),
                              concat([take(model, near) for model in models]),
                              concat([rows_scenario] * m)).view(m, -1).all(dim=0)
        unsafe = near[~safe]
        if unsafe.numel() == 0:
            return command, braked
        out = command.clone()
        out[unsafe] = 0.0
        braked[unsafe] = True
        return out, braked


def corner_models(nominal: MachineParams, bounds: dict[str, float]) -> list[MachineParams]:
    """Machine models that bound the plant: every combination of the values below.

    ``bounds`` maps a field to its worst value: a factor for physical fields
    (for example ``tau`` 3.0 for a spool up to three times slower), taken at
    the nominal value and the bound, and a number of steps for
    ``latency_steps``, taken at every whole step from 0 to the bound, because
    the effect of a delay on the look-ahead is not monotonic in its length
    (a guard planning for 0 and 4 steps once kept only 6 mm at 1 step). The
    nominal model comes first.
    """
    choices = [[(key, None), (key, value)] if key != "latency_steps"
               else [(key, float(k)) for k in range(int(value) + 1)]
               for key, value in bounds.items()]
    out = []
    for combo in product(*choices):
        model = MachineParams(**{f.name: getattr(nominal, f.name).clone()
                                 for f in dataclasses.fields(MachineParams)})
        for key, value in combo:
            if value is None:
                continue
            if key == "latency_steps":
                model.latency_steps.fill_(int(value))
            else:
                setattr(model, key, getattr(model, key) * value)
        out.append(model)
    return out
