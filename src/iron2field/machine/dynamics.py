"""The dynamics contract and the nominal excavator model.

A ``Dynamics`` advances a batch of machines by one control step:

    new_state, events = dynamics.step(state, command, params, dt)

It is pure: the input state is not modified, and everything that evolves is in
the returned ``MachineState``. A model that needs randomness takes it from the
``generator`` argument, so seeded runs stay repeatable. It reports physical
``StepEvents`` and never computes rewards.

Simulators that keep their own state (Isaac Lab) cannot meet this contract;
they plug in at the environment interface instead, and a planner cannot roll
them forward.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from iron2field.machine.params import MachineParams
from iron2field.machine.spec import MachineSpec, SiteGeometry
from iron2field.machine.state import MachineState
from iron2field.physics.hydraulics import apply_deadband, cylinder_velocity, spool_step
from iron2field.physics.kinematics import gravity_torque, joint_points, tip_jacobian
from iron2field.physics.soil import cutting_force, fill_rate, scoop_speed


@dataclass
class StepEvents:
    """Physical facts from one step, each of leading dimension ``n``.

    Material moved out of the bucket this step, split into ``delivered`` (over
    the truck bed) and ``spilled`` (anywhere else), in m^3; ``truck_contact``
    1.0 where the bucket tip is inside the truck bed's footprint below its
    rim; tip position after the step as ``tip_radial``, ``tip_height`` and
    world ``tip_xy``.
    """

    delivered: torch.Tensor
    spilled: torch.Tensor
    truck_contact: torch.Tensor
    tip_radial: torch.Tensor
    tip_height: torch.Tensor
    tip_xy: torch.Tensor


class Dynamics(Protocol):
    """One control step of a batch of machines."""

    spec: MachineSpec
    site: SiteGeometry

    def step(self, state: MachineState, command: torch.Tensor, params: MachineParams,
             dt: float, generator: torch.Generator | None = None,
             ) -> tuple[MachineState, StepEvents]:
        """Advance ``state`` by ``dt`` under ``command`` without modifying it."""
        ...


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angles to (-pi, pi]."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def tip_world(q: torch.Tensor, swing: torch.Tensor, spec: MachineSpec,
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tip radial distance, height above ground, and world (x, y)."""
    points = joint_points(q, spec.geometry)
    radial, height = points[:, 3, 0], points[:, 3, 1]
    xy = torch.stack((radial * torch.cos(swing), radial * torch.sin(swing)), -1)
    return radial, height, xy


class NominalExcavator:
    """The training model: quasi-static valve hydraulics, rigid arm, scalar soil.

    Its simplifications are listed in ``NOT_CLAIMED.md`` and in the
    ``iron2field.physics`` docstrings.
    """

    def __init__(self, spec: MachineSpec, site: SiteGeometry,
                 device: torch.device | str = "cpu") -> None:
        """Precompute fixed tensors from the design data."""
        self.spec = spec
        self.site = site
        self.device = torch.device(device)

        def t(values: list[float] | tuple[float, ...]) -> torch.Tensor:
            """Float tensor on this model's device."""
            return torch.tensor(values, dtype=torch.float32, device=self.device)

        cyl = spec.cylinders
        self.cap_area = t([c.cap_area for c in cyl])
        self.rod_area = t([c.rod_area for c in cyl])
        self.gain = t([c.valve_gain for c in cyl])
        self.max_flow = t([c.max_flow for c in cyl])
        self.arms = t(spec.moment_arms)
        self.q_low = t(spec.joint_low)
        self.q_high = t(spec.joint_high)

    def delayed_command(self, state: MachineState, command: torch.Tensor,
                        params: MachineParams) -> tuple[torch.Tensor, torch.Tensor]:
        """Push ``command`` into the delay line; return (applied command, new queue)."""
        queue = torch.cat((state.command_queue[:, 1:], command.unsqueeze(1)), dim=1)
        last = queue.shape[1] - 1
        index = (last - params.latency_steps.clamp(0, last)).view(-1, 1, 1).expand(-1, 1, 4)
        return queue.gather(1, index).squeeze(1), queue

    def step(self, state: MachineState, command: torch.Tensor, params: MachineParams,
             dt: float, generator: torch.Generator | None = None,
             ) -> tuple[MachineState, StepEvents]:
        """Advance one control step; see the module docstring for the contract."""
        spec, site = self.spec, self.site
        command = command.clamp(-1.0, 1.0)
        applied, queue = self.delayed_command(state, command, params)
        radial, height, _ = tip_world(state.q, state.swing, spec)

        # Valves: deadband and spool lag.
        target = apply_deadband(applied, params.deadband)
        spool = spool_step(state.spool, target, params.tau, dt)

        # Loads: gravity on the arm and payload, plus cutting resistance while
        # the tip is below ground. Resistance opposes the motion the current
        # spool openings would produce under gravity alone, so a stalled
        # cylinder keeps meeting the soil instead of alternating between
        # stall and free motion.
        payload = state.fill * params.soil_density
        gravity = gravity_torque(state.q, spec.geometry, payload)
        zero_swing = torch.zeros_like(state.swing).unsqueeze(-1)
        free_velocity, _ = cylinder_velocity(
            spool, torch.cat((gravity, zero_swing), -1) / self.arms,
            self.cap_area, self.rod_area, self.gain, params.supply_pressure, self.max_flow)
        free_rates = free_velocity / self.arms
        jac = tip_jacobian(state.q, spec.geometry)
        intended = torch.cat((torch.einsum("nij,nj->ni", jac, free_rates[:, :3]),
                              (radial * free_rates[:, 3]).unsqueeze(-1)), -1)
        speed = intended.norm(dim=-1, keepdim=True)
        direction = torch.where(speed > 1e-6, intended / speed.clamp(min=1e-6),
                                torch.zeros_like(intended))
        depth = (-height).clamp(min=0.0)
        in_dig = wrap_angle(state.swing).abs() <= site.dig_half_angle
        cohesion = torch.where(in_dig, params.soil_cohesion,
                               torch.full_like(params.soil_cohesion, spec.hard_cohesion))
        force = cutting_force(depth, spec.bucket_width, params.soil_density, cohesion, spec.soil)
        soil_force = -force.unsqueeze(-1) * direction
        joint_load = gravity - torch.einsum("nij,ni->nj", jac, soil_force[:, :2])
        swing_load = -soil_force[:, 2] * radial
        load = torch.cat((joint_load, swing_load.unsqueeze(-1)), dim=-1)

        # A joint's load torque divided by its signed moment arm is the force
        # opposing cylinder extension; extension drives the boom up, the stick
        # in and the bucket into curl.
        velocity, pressure_fraction = cylinder_velocity(
            spool, load / self.arms, self.cap_area, self.rod_area,
            self.gain, params.supply_pressure, self.max_flow)
        rates = velocity / self.arms

        q_new = (state.q + rates[:, :3] * dt).clamp(self.q_low, self.q_high)
        qdot = (q_new - state.q) / dt
        swing_rate = rates[:, 3]
        swing = state.swing + swing_rate * dt

        new_radial, new_height, tip_xy = tip_world(q_new, swing, spec)
        planar = torch.stack(((new_radial - radial) / dt, (new_height - height) / dt), -1)
        tip_velocity = torch.cat((planar, (new_radial * swing_rate).unsqueeze(-1)), -1)

        # Material: fill while below ground in the trench, moving into the
        # bucket cavity; spill when the cavity tips over; what leaves over the
        # truck bed counts as delivered.
        new_depth = (-new_height).clamp(min=0.0)
        bucket_angle = q_new.sum(dim=-1)
        dig_fill = fill_rate(new_depth, scoop_speed(tip_velocity[:, :2], bucket_angle),
                             spec.bucket_width)
        dig_fill = torch.where(in_dig, dig_fill, torch.zeros_like(dig_fill))
        room = spec.bucket_capacity - state.fill
        fill = state.fill + torch.minimum(dig_fill * dt, room)
        # Backhoe bucket: curling (decreasing bucket angle) turns the cavity
        # toward the machine, so the cavity faces (bucket angle - pi/2) and
        # holds material while it points up by at least ``hold_cosine``.
        cavity_up = -torch.cos(bucket_angle)
        opening = (spec.hold_cosine - cavity_up).clamp(min=0.0)
        out = torch.where(new_depth > 0, torch.zeros_like(fill),
                          (spec.spill_gain * opening * dt).clamp(max=1.0) * fill)
        fill = fill - out
        over_truck = (
            (wrap_angle(swing - site.truck_angle).abs() <= site.truck_half_angle)
            & (new_radial >= site.truck_radius[0]) & (new_radial <= site.truck_radius[1])
        )
        above_bed = new_height > site.truck_height
        delivered = torch.where(over_truck & above_bed, out, torch.zeros_like(out))

        new_state = MachineState(
            q=q_new, swing=swing, qdot=qdot, swing_rate=swing_rate, spool=spool,
            fill=fill, tip_velocity=tip_velocity, pressure_fraction=pressure_fraction,
            command_queue=queue,
        )
        events = StepEvents(
            delivered=delivered, spilled=out - delivered,
            truck_contact=(over_truck & ~above_bed).float(),
            tip_radial=new_radial, tip_height=new_height, tip_xy=tip_xy,
        )
        return new_state, events
