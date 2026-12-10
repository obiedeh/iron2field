"""Excavator dig-and-load task as a batched, auto-resetting vector environment.

The interface follows gymnasium's vector-environment convention:
``reset(seed)`` returns ``(obs, info)`` and ``step(action)`` returns ``(obs,
reward, terminated, truncated, info)`` as tensors of shape ``(num_envs, ...)``,
with finished environments reset in place. Isaac Lab's direct workflow uses
the same step signature with observations in a dictionary, so an Isaac Lab
backend needs a thin adapter.

The task: dig in the trench sector in front of the machine, carry the
material, and dump it into a truck bed at a fixed swing angle, for a fixed
episode length. A person may stand in the swing path. Actions are the four
spool commands (boom, stick, bucket, swing) in [-1, 1].

Reward has four named terms, reported separately in ``info``:

* productivity: material delivered into the truck (m^3);
* safety: steps with the bucket inside the person's exclusion radius, and
  bucket contact with the truck bed;
* machine health: load pressure above 90 % of relief, and command jerk;
* operator quality: material spilled outside the truck (m^3).

Physical simplifications are listed in ``NOT_CLAIMED.md`` and in the
``hydraulics``, ``kinematics`` and ``soil`` docstrings. Material is a scalar
fill volume, not particles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from iron2field.hydraulics import (
    CylinderParams,
    apply_deadband,
    cylinder_velocity,
    spool_step,
)
from iron2field.kinematics import (
    ArmGeometry,
    gravity_torque,
    joint_points,
    tip_jacobian,
)
from iron2field.soil import SoilParams, cutting_force, fill_rate, scoop_speed


def _default_cylinders() -> tuple[CylinderParams, ...]:
    """Boom (two cylinders), stick, bucket and swing motor for a ~20 t class."""
    return (
        CylinderParams(cap_area=0.0226, rod_area=0.0136, no_load_speed=0.30),
        CylinderParams(cap_area=0.0154, rod_area=0.0092, no_load_speed=0.35),
        CylinderParams(cap_area=0.0113, rod_area=0.0068, no_load_speed=0.30),
        # Swing motor written as a cylinder with a unit moment arm: area times
        # relief pressure is the holding torque, speed is in rad/s.
        CylinderParams(cap_area=0.002, rod_area=0.002, no_load_speed=0.5,
                       max_flow=0.002),
    )


@dataclass(frozen=True)
class DigTaskConfig:
    """Geometry, actuators, soil, site layout and reward weights."""

    dt: float = 0.05
    episode_seconds: float = 60.0
    geometry: ArmGeometry = field(default_factory=ArmGeometry)
    cylinders: tuple[CylinderParams, ...] = field(default_factory=_default_cylinders)
    # Signed: extending the stick cylinder pulls the stick in and extending the
    # bucket cylinder curls the bucket, both decreasing their joint angles, so
    # digging works on the cap side as on a real backhoe.
    moment_arms: tuple[float, float, float, float] = (0.6, -0.8, -0.4, 1.0)
    joint_low: tuple[float, float, float] = (-0.6, -2.7, -2.4)
    joint_high: tuple[float, float, float] = (1.2, -0.4, 1.6)
    soil: SoilParams = field(default_factory=SoilParams)
    hard_cohesion: float = 500e3
    bucket_width: float = 1.0
    bucket_capacity: float = 1.0
    hold_cosine: float = 0.2
    spill_gain: float = 4.0
    dig_half_angle: float = 0.26
    truck_angle: float = math.pi / 2
    truck_half_angle: float = 0.17
    truck_radius: tuple[float, float] = (5.0, 8.0)
    truck_height: float = 2.5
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


OBS_DIM = 26
ACT_DIM = 4


class ExcavatorDigEnv:
    """Batched dig-and-load task on one torch device."""

    def __init__(self, num_envs: int, cfg: DigTaskConfig | None = None,
                 device: str | torch.device = "cpu") -> None:
        """Allocate state for ``num_envs`` environments; call ``reset`` next."""
        self.cfg = cfg or DigTaskConfig()
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.max_steps = round(self.cfg.episode_seconds / self.cfg.dt)
        self.observation_shape = (OBS_DIM,)
        self.action_shape = (ACT_DIM,)
        def t(values):
            """Float tensor on this environment's device."""
            return torch.tensor(values, dtype=torch.float32, device=self.device)

        cyl = self.cfg.cylinders
        self._cap_area = t([c.cap_area for c in cyl])
        self._rod_area = t([c.rod_area for c in cyl])
        self._gain = t([c.valve_gain for c in cyl])
        self._max_flow = t([c.max_flow for c in cyl])
        self._arms = t(self.cfg.moment_arms)
        self._q_low = t(self.cfg.joint_low)
        self._q_high = t(self.cfg.joint_high)
        # Per-environment parameters, so randomization and system
        # identification can change them without touching the dynamics code.
        n = num_envs
        self.supply_pressure = t([c.supply_pressure for c in cyl]).repeat(n, 1)
        self.deadband = t([c.deadband for c in cyl]).repeat(n, 1)
        self.tau = t([c.tau for c in cyl]).repeat(n, 1)
        self.soil_density = torch.full((n,), self.cfg.soil.density, device=self.device)
        self.soil_cohesion = torch.full((n,), self.cfg.soil.cohesion, device=self.device)
        self._generator = torch.Generator(device=self.device)
        self._allocate()

    def _allocate(self) -> None:
        """Create zeroed state tensors."""
        n, dev = self.num_envs, self.device
        self.q = torch.zeros(n, 3, device=dev)
        self.swing = torch.zeros(n, device=dev)
        self.qdot = torch.zeros(n, 3, device=dev)
        self.swing_rate = torch.zeros(n, device=dev)
        self.spool = torch.zeros(n, 4, device=dev)
        self.last_action = torch.zeros(n, 4, device=dev)
        self.pressure_fraction = torch.zeros(n, 4, device=dev)
        self.fill = torch.zeros(n, device=dev)
        self.step_count = torch.zeros(n, dtype=torch.long, device=dev)
        self.person_present = torch.zeros(n, dtype=torch.bool, device=dev)
        self.person_xy = torch.zeros(n, 2, device=dev)
        self.tip_velocity = torch.zeros(n, 3, device=dev)
        self.episode = {k: torch.zeros(n, device=dev) for k in (
            "delivered", "spilled", "violation_steps", "truck_contacts",
            "peak_pressure", "return")}

    def _uniform(self, count: int, low: float, high: float) -> torch.Tensor:
        """Uniform samples from the environment's own generator."""
        u = torch.rand(count, generator=self._generator, device=self.device)
        return low + (high - low) * u

    def _reset_idx(self, idx: torch.Tensor) -> None:
        """Reset the listed environments to a carry pose near the trench."""
        k = int(idx.numel())
        if k == 0:
            return
        self.q[idx, 0] = self._uniform(k, 0.6, 0.9)
        self.q[idx, 1] = self._uniform(k, -1.6, -1.2)
        self.q[idx, 2] = self._uniform(k, -2.2, -1.8)
        self.swing[idx] = self._uniform(k, -0.2, 0.2)
        self.qdot[idx] = 0.0
        self.swing_rate[idx] = 0.0
        self.spool[idx] = 0.0
        self.last_action[idx] = 0.0
        self.pressure_fraction[idx] = 0.0
        self.fill[idx] = 0.0
        self.step_count[idx] = 0
        self.tip_velocity[idx] = 0.0
        present = self._uniform(k, 0.0, 1.0) < self.cfg.person_probability
        angle = self._uniform(k, *self.cfg.person_angle)
        radius = self._uniform(k, *self.cfg.person_radius)
        self.person_present[idx] = present
        self.person_xy[idx, 0] = radius * torch.cos(angle)
        self.person_xy[idx, 1] = radius * torch.sin(angle)
        for value in self.episode.values():
            value[idx] = 0.0

    def reset(self, seed: int | None = None) -> tuple[torch.Tensor, dict]:
        """Reset every environment; a seed makes the episode stream repeatable."""
        if seed is not None:
            self._generator.manual_seed(seed)
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        return self._observe(), {}

    def tip_world(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tip radial distance, height above ground, and world (x, y)."""
        points = joint_points(self.q, self.cfg.geometry)
        radial, height = points[:, 3, 0], points[:, 3, 1]
        xy = torch.stack((radial * torch.cos(self.swing), radial * torch.sin(self.swing)), -1)
        return radial, height, xy

    def _wrap(self, angle: torch.Tensor) -> torch.Tensor:
        """Wrap angles to (-pi, pi]."""
        return torch.atan2(torch.sin(angle), torch.cos(angle))

    def step(self, action: torch.Tensor):
        """Advance one control step; finished environments reset in place."""
        cfg = self.cfg
        action = action.to(self.device).clamp(-1.0, 1.0)
        radial, height, _ = self.tip_world()

        # Hydraulics first: deadband and spool lag.
        target = apply_deadband(action, self.deadband)
        self.spool = spool_step(self.spool, target, self.tau, cfg.dt)

        # Loads: gravity on the arm and payload, plus cutting resistance while
        # the tip is below ground. Resistance opposes the motion the current
        # spool openings would produce under gravity alone, so a stalled
        # cylinder keeps meeting the soil instead of alternating between
        # stall and free motion.
        payload = self.fill * self.soil_density
        gravity = gravity_torque(self.q, cfg.geometry, payload)
        zero_swing = torch.zeros_like(self.swing).unsqueeze(-1)
        free_velocity, _ = cylinder_velocity(
            self.spool, torch.cat((gravity, zero_swing), -1) / self._arms,
            self._cap_area, self._rod_area, self._gain, self.supply_pressure,
            self._max_flow)
        free_rates = free_velocity / self._arms
        jac = tip_jacobian(self.q, cfg.geometry)
        intended = torch.cat((torch.einsum("nij,nj->ni", jac, free_rates[:, :3]),
                              (radial * free_rates[:, 3]).unsqueeze(-1)), -1)
        speed = intended.norm(dim=-1, keepdim=True)
        direction = torch.where(speed > 1e-6, intended / speed.clamp(min=1e-6),
                                torch.zeros_like(intended))
        depth = (-height).clamp(min=0.0)
        in_dig = self._wrap(self.swing).abs() <= cfg.dig_half_angle
        cohesion = torch.where(in_dig, self.soil_cohesion,
                               torch.full_like(self.soil_cohesion, cfg.hard_cohesion))
        force = cutting_force(depth, cfg.bucket_width, self.soil_density, cohesion, cfg.soil)
        soil_force = -force.unsqueeze(-1) * direction
        joint_load = gravity - torch.einsum("nij,ni->nj", jac, soil_force[:, :2])
        swing_load = -soil_force[:, 2] * radial
        load = torch.cat((joint_load, swing_load.unsqueeze(-1)), dim=-1)

        # A joint's load torque divided by its signed moment arm is the force
        # opposing cylinder extension; extension drives the boom up, the stick
        # in and the bucket into curl.
        velocity, self.pressure_fraction = cylinder_velocity(
            self.spool, load / self._arms, self._cap_area, self._rod_area,
            self._gain, self.supply_pressure, self._max_flow)
        rates = velocity / self._arms

        q_new = (self.q + rates[:, :3] * cfg.dt).clamp(self._q_low, self._q_high)
        self.qdot = (q_new - self.q) / cfg.dt
        self.q = q_new
        self.swing_rate = rates[:, 3]
        self.swing = self.swing + self.swing_rate * cfg.dt

        new_radial, new_height, tip_xy = self.tip_world()
        planar = torch.stack(((new_radial - radial) / cfg.dt, (new_height - height) / cfg.dt), -1)
        self.tip_velocity = torch.cat((planar, (new_radial * self.swing_rate).unsqueeze(-1)), -1)

        # Material: fill while below ground in the trench, spill when the
        # bucket opens; what leaves over the truck bed counts as delivered.
        new_depth = (-new_height).clamp(min=0.0)
        # Only motion toward the cavity opening scoops material in; plunging
        # teeth-first or moving sideways does not.
        bucket_angle = self.q.sum(dim=-1)
        dig_fill = fill_rate(new_depth, scoop_speed(self.tip_velocity[:, :2], bucket_angle),
                             cfg.bucket_width)
        dig_fill = torch.where(in_dig, dig_fill, torch.zeros_like(dig_fill))
        room = cfg.bucket_capacity - self.fill
        self.fill = self.fill + torch.minimum(dig_fill * cfg.dt, room)
        # Backhoe bucket: curling (decreasing bucket angle) turns the cavity
        # toward the machine, so the cavity faces (bucket angle - pi/2) and
        # holds material while it points up by at least ``hold_cosine``.
        cavity_up = -torch.cos(bucket_angle)
        opening = (cfg.hold_cosine - cavity_up).clamp(min=0.0)
        out = torch.where(new_depth > 0, torch.zeros_like(self.fill),
                          (cfg.spill_gain * opening * cfg.dt).clamp(max=1.0) * self.fill)
        self.fill = self.fill - out
        over_truck = (
            (self._wrap(self.swing - cfg.truck_angle).abs() <= cfg.truck_half_angle)
            & (new_radial >= cfg.truck_radius[0]) & (new_radial <= cfg.truck_radius[1])
        )
        above_bed = new_height > cfg.truck_height
        delivered = torch.where(over_truck & above_bed, out, torch.zeros_like(out))
        spilled = out - delivered
        truck_contact = (over_truck & ~above_bed).float()

        # Person: horizontal distance to the tip, if the tip is low enough
        # to reach a standing person within the exclusion radius.
        gap = (tip_xy - self.person_xy).norm(dim=-1)
        vertical = (new_height - cfg.person_height).clamp(min=0.0)
        violation = (self.person_present
                     & (torch.sqrt(gap**2 + vertical**2) < cfg.exclusion_radius)).float()

        # Clamp what the reward sees: fractions above 1 are load the relief
        # setting cannot hold, and their size is not meaningful.
        over = (self.pressure_fraction.clamp(max=1.2) - 0.9).clamp(min=0.0).sum(dim=-1)
        jerk = ((action - self.last_action) ** 2).sum(dim=-1)
        self.last_action = action

        terms = {
            "productivity": cfg.w_productivity * delivered,
            "safety": -cfg.w_safety * (violation + truck_contact),
            "machine_health": -cfg.w_pressure * over - cfg.w_jerk * jerk,
            "operator_quality": -cfg.w_spill * spilled,
        }
        reward = sum(terms.values())

        ep = self.episode
        ep["delivered"] += delivered
        ep["spilled"] += spilled
        ep["violation_steps"] += violation
        ep["truck_contacts"] += truck_contact
        ep["peak_pressure"] = torch.maximum(ep["peak_pressure"],
                                            self.pressure_fraction.clamp(max=1.2).max(dim=-1).values)
        ep["return"] += reward

        self.step_count += 1
        truncated = self.step_count >= self.max_steps
        terminated = torch.zeros_like(truncated)
        info = {"reward_terms": terms}
        done_idx = truncated.nonzero(as_tuple=False).squeeze(-1)
        if done_idx.numel():
            info["final_episode"] = {k: v[done_idx].clone() for k, v in ep.items()}
            info["final_index"] = done_idx
            self._reset_idx(done_idx)
        return self._observe(), reward, terminated, truncated, info

    def _observe(self) -> torch.Tensor:
        """Observation vector, scaled to roughly unit range."""
        cfg = self.cfg
        radial, height, _ = self.tip_world()
        sin_s, cos_s = torch.sin(self.swing), torch.cos(self.swing)
        to_truck = self._wrap(cfg.truck_angle - self.swing)
        to_dig = self._wrap(-self.swing)
        # Person position in the machine's rotating frame.
        px = cos_s * self.person_xy[:, 0] + sin_s * self.person_xy[:, 1]
        py = -sin_s * self.person_xy[:, 0] + cos_s * self.person_xy[:, 1]
        present = self.person_present.float()
        return torch.cat((
            self.q,
            torch.stack((sin_s, cos_s), -1),
            self.qdot,
            self.swing_rate.unsqueeze(-1),
            self.spool,
            (self.fill / cfg.bucket_capacity).unsqueeze(-1),
            self.pressure_fraction.clamp(max=1.2),
            torch.stack((radial / 10.0, height / 5.0, to_truck, to_dig), -1),
            torch.stack((present * px / 10.0, present * py / 10.0, present), -1),
            (self.step_count.float() / self.max_steps).unsqueeze(-1),
        ), dim=-1)
