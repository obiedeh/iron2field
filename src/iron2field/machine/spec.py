"""Fixed design data: the machine as built and the site as laid out.

``MachineSpec`` is what a manufacturer's data sheet would give: geometry,
cylinder areas, valve sizing, joint limits, bucket size. ``SiteGeometry`` is
where the trench and the truck are. Both are frozen and shared by every
environment in a batch; what varies per machine (pressures, time constants,
soil) lives in ``MachineParams``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from iron2field.physics.hydraulics import CylinderParams
from iron2field.physics.kinematics import ArmGeometry
from iron2field.physics.soil import SoilParams


def default_cylinders() -> tuple[CylinderParams, ...]:
    """Boom (two cylinders), stick, bucket and swing motor for a ~20 t class."""
    return (
        CylinderParams(cap_area=0.0226, rod_area=0.0136, no_load_speed=0.30),
        CylinderParams(cap_area=0.0154, rod_area=0.0092, no_load_speed=0.35),
        CylinderParams(cap_area=0.0113, rod_area=0.0068, no_load_speed=0.30),
        # Swing motor written as a cylinder with a unit moment arm: area times
        # relief pressure is the holding torque, speed is in rad/s.
        CylinderParams(cap_area=0.002, rod_area=0.002, no_load_speed=0.5, max_flow=0.002),
    )


@dataclass(frozen=True)
class MachineSpec:
    """Design data for a backhoe excavator."""

    geometry: ArmGeometry = field(default_factory=ArmGeometry)
    cylinders: tuple[CylinderParams, ...] = field(default_factory=default_cylinders)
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
    max_latency_steps: int = 0


@dataclass(frozen=True)
class SiteGeometry:
    """Trench sector and truck bed, in the machine's swing frame."""

    dig_half_angle: float = 0.26
    truck_angle: float = math.pi / 2
    truck_half_angle: float = 0.17
    truck_radius: tuple[float, float] = (5.0, 8.0)
    truck_height: float = 2.5
