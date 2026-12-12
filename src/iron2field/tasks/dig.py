"""Dig-and-load task: site scenario, reset sampling, reward terms, observation.

The task never integrates physics. It samples where machines start and where
a person stands, turns the machine model's ``StepEvents`` into named reward
terms, and builds the observation a controller sees.

Reward terms, reported separately and summed with the weights below:

* ``productivity``: material delivered into the truck (m^3);
* ``safety``: steps with the bucket tip inside the person's exclusion radius,
  and bucket contact with the truck bed;
* ``machine_health``: load pressure above 90 % of relief (fraction clamped at
  1.2, since larger values only mean a stall), and command jerk;
* ``operator_quality``: material spilled outside the truck (m^3).

``DigPotential`` adds the optional ``shaping`` term of ``ExcavatorDig-v1``:
potential-based shaping, ``gamma * phi(s') - phi(s)`` with ``phi = 0`` at the
end of an episode, which leaves the optimal policy of the task reward
unchanged (Ng, Harada and Russell, 1999) when ``gamma`` is the learner's
discount. The potential rises with the bucket's fill and, for a loaded
bucket, with how close the tip is to the dump pose over the truck.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import torch

from iron2field.machine.dynamics import StepEvents, tip_world, wrap_angle
from iron2field.machine.spec import MachineSpec, SiteGeometry
from iron2field.machine.state import MachineState

# Observation layout: (name, width), in order. Controllers decode by name.
OBS_LAYOUT: tuple[tuple[str, int], ...] = (
    ("q", 3),
    ("swing_sin_cos", 2),
    ("qdot", 3),
    ("swing_rate", 1),
    ("spool", 4),
    ("fill_fraction", 1),
    ("pressure_fraction", 4),
    ("tip_radial_over_10", 1),
    ("tip_height_over_5", 1),
    ("to_truck", 1),
    ("to_dig", 1),
    ("person_xy_over_10", 2),
    ("person_present", 1),
    ("time_fraction", 1),
)
OBS_DIM = sum(width for _, width in OBS_LAYOUT)
ACT_DIM = 4


def obs_slice(name: str) -> slice:
    """Column slice of the named observation field."""
    start = 0
    for field_name, width in OBS_LAYOUT:
        if field_name == name:
            return slice(start, start + width)
        start += width
    raise KeyError(name)


@dataclass(frozen=True)
class DigTaskParams:
    """Initial-state ranges, the person scenario and reward weights."""

    init_boom: tuple[float, float] = (0.6, 0.9)
    init_stick: tuple[float, float] = (-1.6, -1.2)
    init_bucket: tuple[float, float] = (-2.2, -1.8)
    init_swing: tuple[float, float] = (-0.2, 0.2)
    person_probability: float = 0.5
    person_angle: tuple[float, float] = (0.5, 1.1)
    person_radius: tuple[float, float] = (5.0, 8.0)
    person_height: float = 1.8
    exclusion_radius: float = 2.5
    w_productivity: float = 10.0
    w_safety: float = 1.0
    w_pressure: float = 0.1
    w_jerk: float = 0.01
    w_spill: float = 5.0


@dataclass
class Scenario:
    """Per-environment scenario: whether a person is present, and where."""

    person_present: torch.Tensor
    person_xy: torch.Tensor

    def assign(self, idx: torch.Tensor, other: Scenario) -> None:
        """Overwrite rows ``idx`` with ``other``."""
        for f in dataclasses.fields(self):
            getattr(self, f.name)[idx] = getattr(other, f.name)


class DigTask:
    """Reset sampling, reward and observation for dig-and-load."""

    def __init__(self, params: DigTaskParams, spec: MachineSpec, site: SiteGeometry) -> None:
        """Bind task parameters to the machine design and site."""
        self.params = params
        self.spec = spec
        self.site = site

    def sample_initial(self, n: int, generator: torch.Generator,
                       device: torch.device) -> tuple[MachineState, Scenario]:
        """Sample ``n`` start states near the trench and their scenarios."""
        p = self.params

        def uniform(bounds: tuple[float, float]) -> torch.Tensor:
            """Uniform samples from the task's generator (a CPU generator).

            Drawing on the CPU and moving the result makes a seed produce the
            same scenarios on every device, so evaluations pair across boards.
            """
            u = torch.rand(n, generator=generator).to(device)
            return bounds[0] + (bounds[1] - bounds[0]) * u

        state = MachineState.zeros(n, self.spec.max_latency_steps, device)
        state.q[:, 0] = uniform(p.init_boom)
        state.q[:, 1] = uniform(p.init_stick)
        state.q[:, 2] = uniform(p.init_bucket)
        state.swing[:] = uniform(p.init_swing)
        present = uniform((0.0, 1.0)) < p.person_probability
        angle = uniform(p.person_angle)
        radius = uniform(p.person_radius)
        xy = torch.stack((radius * torch.cos(angle), radius * torch.sin(angle)), -1)
        return state, Scenario(person_present=present, person_xy=xy)

    def reward(self, state: MachineState, events: StepEvents, command: torch.Tensor,
               prev_command: torch.Tensor, scenario: Scenario,
               violation: torch.Tensor | None = None,
               ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Return (named reward terms, exclusion-zone violation flag).

        By default a violation is the bucket tip inside the zone; a task
        version that tests more of the machine passes its own ``violation``.
        """
        p = self.params
        if violation is None:
            # Horizontal distance to the tip, plus the height above a standing
            # person: inside the exclusion radius counts as a violation.
            gap = (events.tip_xy - scenario.person_xy).norm(dim=-1)
            vertical = (events.tip_height - p.person_height).clamp(min=0.0)
            violation = (scenario.person_present
                         & (torch.sqrt(gap**2 + vertical**2) < p.exclusion_radius)).float()
        over = (state.pressure_fraction.clamp(max=1.2) - 0.9).clamp(min=0.0).sum(dim=-1)
        jerk = ((command - prev_command) ** 2).sum(dim=-1)
        terms = {
            "productivity": p.w_productivity * events.delivered,
            "safety": -p.w_safety * (violation + events.truck_contact),
            "machine_health": -p.w_pressure * over - p.w_jerk * jerk,
            "operator_quality": -p.w_spill * events.spilled,
        }
        return terms, violation

    def in_exclusion_zone(self, state: MachineState, scenario: Scenario) -> torch.Tensor:
        """Whether each bucket tip is inside the person's exclusion zone now.

        The same test ``reward`` applies to the tip after a step.
        """
        p = self.params
        _, height, xy = tip_world(state.q, state.swing, self.spec)
        gap = (xy - scenario.person_xy).norm(dim=-1)
        vertical = (height - p.person_height).clamp(min=0.0)
        return scenario.person_present & (torch.sqrt(gap**2 + vertical**2) < p.exclusion_radius)

    def observe(self, state: MachineState, scenario: Scenario,
                time_fraction: torch.Tensor) -> torch.Tensor:
        """Observation vector, laid out as ``OBS_LAYOUT``, scaled to about unit range."""
        radial, height, _ = tip_world(state.q, state.swing, self.spec)
        sin_s, cos_s = torch.sin(state.swing), torch.cos(state.swing)
        to_truck = wrap_angle(self.site.truck_angle - state.swing)
        to_dig = wrap_angle(-state.swing)
        # Person position in the machine's rotating frame.
        px = cos_s * scenario.person_xy[:, 0] + sin_s * scenario.person_xy[:, 1]
        py = -sin_s * scenario.person_xy[:, 0] + cos_s * scenario.person_xy[:, 1]
        present = scenario.person_present.float()
        return torch.cat((
            state.q,
            torch.stack((sin_s, cos_s), -1),
            state.qdot,
            state.swing_rate.unsqueeze(-1),
            state.spool,
            (state.fill / self.spec.bucket_capacity).unsqueeze(-1),
            state.pressure_fraction.clamp(max=1.2),
            torch.stack((radial / 10.0, height / 5.0, to_truck, to_dig), -1),
            torch.stack((present * px / 10.0, present * py / 10.0, present), -1),
            time_fraction.unsqueeze(-1),
        ), dim=-1)


@dataclass(frozen=True)
class ShapingParams:
    """Weights of the dig-and-load potential and the discount it assumes.

    A full bucket is worth ``w_fill``; held at the dump pose it is worth
    ``w_fill + w_carry``. Both stay below the productivity reward for
    delivering a full bucket, so dumping always pays more than holding.
    """

    w_fill: float = 3.0
    w_carry: float = 4.0
    gamma: float = 0.995


class DigPotential:
    """State potential for shaping: fill, and closeness to the dump pose."""

    def __init__(self, params: ShapingParams, spec: MachineSpec, site: SiteGeometry) -> None:
        """Bind weights to the machine design and site."""
        self.params = params
        self.spec = spec
        self.site = site

    def __call__(self, state: MachineState) -> torch.Tensor:
        """Potential of each environment's state, shape ``(num_envs,)``.

        Closeness is the mean of three terms in [0, 1]: swing angle to the
        truck, tip height relative to the truck bed, and tip radius relative to
        the bed's radial span.
        """
        p, site = self.params, self.site
        fill = state.fill / self.spec.bucket_capacity
        radial, height, _ = tip_world(state.q, state.swing, self.spec)
        angle = 1.0 - wrap_angle(state.swing - site.truck_angle).abs() / math.pi
        lift = (height / site.truck_height).clamp(0.0, 1.0)
        near, far = site.truck_radius
        middle, half = 0.5 * (near + far), 0.5 * (far - near)
        reach = 1.0 - (((radial - middle).abs() - half).clamp(min=0.0) / middle).clamp(max=1.0)
        closeness = (angle + lift + reach) / 3.0
        return fill * (p.w_fill + p.w_carry * closeness)

